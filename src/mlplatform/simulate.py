"""Send traffic to the API and print the drift report."""

from __future__ import annotations

import argparse

import httpx2 as httpx
import pandas as pd

from mlplatform.config import Settings
from mlplatform.data import load_dataset, split_dataset

SHIFTED_FEATURES = ("mean_radius", "mean_perimeter", "mean_area")
SCENARIOS = ("baseline", "shifted")


def scenario_rows(name: str, settings: Settings, factor: float) -> pd.DataFrame:
    rows = split_dataset(load_dataset(), settings.test_size, settings.random_state).X_test.copy()
    if name == "shifted":
        rows[list(SHIFTED_FEATURES)] *= factor
    return rows


def send(client: httpx.Client, rows: pd.DataFrame, batch_size: int = 32) -> list[float]:
    scores: list[float] = []
    for start in range(0, len(rows), batch_size):
        batch = rows.iloc[start : start + batch_size].to_dict(orient="records")
        response = client.post("/predict", json={"instances": batch})
        response.raise_for_status()
        scores += [p["malignant_probability"] for p in response.json()["predictions"]]
    return scores


def print_report(name: str, scores: list[float], report: dict, top: int) -> None:
    print(f"\n== {name}: {len(scores)} rows, model version {report['model_version']} ==")
    print(f"mean predicted probability of malignant: {sum(scores) / len(scores):.3f}")
    print(f"overall drift status: {report['status']}")
    if report["status"] == "insufficient_data":
        print(f"need {report['min_samples']} rows in the window, have {report['n_live']}")
        return
    print(f"{'variable':<28}{'PSI':>8}{'noise 99%':>11}  status")
    score = report["score"]
    print(
        f"{'(model score)':<28}{score['psi']:>8.3f}{score['noise_threshold']:>11.3f}"
        f"  {score['status']}"
    )
    for row in report["features"][:top]:
        print(
            f"{row['feature']:<28}{row['psi']:>8.3f}{row['noise_threshold']:>11.3f}"
            f"  {row['status']}"
        )
    flagged = sum(row["status"] != "ok" for row in report["features"])
    print(f"features flagged: {flagged} of {len(report['features'])}")


def run_scenario(
    client: httpx.Client, name: str, settings: Settings, factor: float, top: int
) -> dict:
    scores = send(client, scenario_rows(name, settings, factor))
    report = client.get("/drift").json()
    print_report(name, scores, report, top)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", help="base URL of a running API; omit to run in-process")
    parser.add_argument("--factor", type=float, default=1.3, help="multiplier for the shift")
    parser.add_argument("--top", type=int, default=6, help="features to print per scenario")
    args = parser.parse_args()
    settings = Settings.from_env()

    if args.url:
        with httpx.Client(base_url=args.url, timeout=30) as client:
            for name in SCENARIOS:
                # Reload empties the server's drift window so the scenarios do not mix.
                client.post("/model/reload").raise_for_status()
                run_scenario(client, name, settings, args.factor, args.top)
        return

    # Imported here so that the HTTP mode does not need the serving stack.
    from fastapi.testclient import TestClient

    from mlplatform.serving.app import create_app

    for name in SCENARIOS:
        with TestClient(create_app(settings)) as client:
            run_scenario(client, name, settings, args.factor, args.top)


if __name__ == "__main__":
    main()
