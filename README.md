# ml-platform-in-a-box

A small ML lifecycle around one tabular classifier: data validation, training, experiment
tracking and a model registry in MLflow, a promotion gate, a FastAPI service that serves the
registered model, and drift monitoring that compares live inputs with the training data.

It exists to have every stage of the lifecycle in one repository that is small enough to read
in an afternoon. The model is deliberately simple (breast cancer diagnosis on the 569-row
dataset that ships with scikit-learn). The parts around the model are what the project is about.

## How it works

```
                 python -m mlplatform.pipeline --model <logreg|gbm>
 +----------+    +------------+    +---------+    +-----------------+    +------+
 | dataset  | -> | validation | -> | train + | -> | MLflow run +    | -> | gate |
 | (sklearn)|    | 9 checks   |    | 5-fold  |    | registry version|    +------+
 +----------+    +------------+    | CV      |    +-----------------+       |
                   fails: run      +---------+      params, metrics,        | passes: move the
                   marked FAILED,                   validation report,      v "champion" alias
                   nothing registered               drift reference    +-----------+
                                                                       | registry  |
                                                                       +-----------+
                                                                            |
              POST /predict                                                 | load champion
 client ------------------------> +--------------------------------+ <------+ + drift reference
              GET /drift          | FastAPI                        |
        <------------------------ | last N request rows in memory  |
          PSI per feature         +--------------------------------+
          and for the score
```

### Validation (`validation.py`)

Nine checks run before training: expected columns, row count,
numeric types, no NaN or infinite values, no negative measurements, no constant features,
a binary target, class balance, and duplicate share. If one fails, the MLflow run is marked
FAILED, the report is still logged as an artifact, and nothing is registered.

### Training (`train.py`, `pipeline.py`)

A stratified 80/20 split with a fixed seed, so every
run is scored on the same 114 test rows. Two model kinds: logistic regression on standardised
features, and gradient boosting. Each run logs parameters, the 5-fold cross-validated ROC AUC,
test metrics, the validation report, the model, and a drift reference (see below). The target
is flipped from scikit-learn's encoding so that 1 means malignant and recall means "share of
malignant cases caught".

### Promotion gate (`registry.py`)

The registry has one alias, `champion`, and the API serves
whichever version holds it. A new version takes the alias only if:

1. test ROC AUC is at least 0.95 and test recall at least 0.90,
2. its ROC AUC beats the current champion's by at least 0.001, and
3. its recall is not lower than the champion's.

The decision and the reasons are written to the model version's tags (`gate.decision`,
`gate.reasons`, `gate.compared_with`). The thresholds come from environment variables, listed
in `.env.example`.

### Serving (`serving/`)

The API loads the champion at startup. `POST /model/reload` picks up
a newly promoted version without a restart.

| Endpoint | What it does |
| --- | --- |
| `GET /health` | Liveness, and whether a model is loaded |
| `GET /model` | Name, version, run id and feature list of the loaded model |
| `POST /predict` | Scores 1 to 1000 rows. Missing or unknown feature names and non-finite values get a 422 |
| `GET /drift` | PSI report for the rows currently in the window |
| `POST /model/reload` | Loads the current champion and empties the drift window |

### Drift monitoring (`drift.py`)

At training time each feature is cut into ten quantile bins
and the share of training rows per bin is stored as `drift_reference.json` next to the model.
The same is done for the model's own output, using out-of-fold predictions, since scores on
rows the model was fitted on would be too confident. The API keeps the last 500 request rows
in memory and computes, per variable,

```
PSI = sum over bins of (live_share - train_share) * ln(live_share / train_share)
```

The usual reading of PSI is "below 0.1 stable, above 0.25 shifted". Those cut-offs assume large
samples, and with a few hundred rows PSI is well above zero from sampling noise alone. With no
drift, PSI divided by `(1/n_train + 1/n_live)` is approximately chi-square distributed with
`bins - 1` degrees of freedom, so the report also gives the 99th percentile of that
distribution as a noise threshold. A variable is flagged only if its PSI is above both the
conventional cut-off and the noise threshold. `tests/test_drift.py` checks the approximation
by simulation.

MLflow is the only stateful component. Locally it is a SQLite file plus an `mlruns/` folder;
under docker compose it is an MLflow server with a named volume.

## How to run

Requires Python 3.12 or 3.13. No API keys or accounts are needed.

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"

# Train two candidates. Each run goes through validation, training and the gate.
.venv/bin/python -m mlplatform.pipeline --model logreg
.venv/bin/python -m mlplatform.pipeline --model gbm

# Send the test rows through the API in-process, once as they are and once with a
# synthetic shift, and print the drift report for each.
.venv/bin/python -m mlplatform.simulate

# Serve over HTTP, and browse runs and the registry.
.venv/bin/python -m uvicorn mlplatform.serving.app:create_app --factory --port 8000
.venv/bin/python -m mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

`make install`, `make pipeline`, `make simulate`, `make serve` and `make ui` wrap the same
commands. `make clean` deletes the local MLflow state.

With Docker:

```bash
docker compose up --build                    # MLflow on :5000, API on :8000
docker compose --profile demo up traffic     # optional: run the drift simulation against the API
```

Compose starts the MLflow server, runs the pipeline once for both model kinds, and starts the
API after the pipeline has exited successfully. This has not been run yet; see "Not run yet".

A request looks like this, with all 30 features in each instance (`GET /model` lists them):

```bash
curl -X POST localhost:8000/predict -H 'content-type: application/json' \
  -d '{"instances": [{"mean_radius": 14.1, "mean_texture": 19.3, "...": 0.0}]}'
```

## Tests

```bash
.venv/bin/python -m pytest
```

55 tests, about 15 seconds on a macOS laptop. They cover the validation checks, the PSI arithmetic
and the noise threshold, the gate rules, the pipeline against a temporary SQLite-backed MLflow
store (promotion, rejection of an identical retrain, a failed validation), and the API through
FastAPI's test client (predictions equal to the registered model's, input errors, drift on
shifted traffic, startup without a champion). Nothing in the suite needs Docker or network
access. `.github/workflows/tests.yml` runs lint and tests on Python 3.12 and 3.13.

## Results

Everything in this section came from the commands shown, run on 19 December 2026 on macOS with
Python 3.13.9, MLflow 3.18.2 and scikit-learn 1.10.0, starting from an empty MLflow store.

### Training and the gate

```bash
.venv/bin/python -m mlplatform.pipeline --model logreg
.venv/bin/python -m mlplatform.pipeline --model gbm
```

455 training rows, 114 test rows (42 malignant).

| Version | Model | CV ROC AUC | Test ROC AUC | Test recall | Test precision | Test accuracy | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | logistic regression | 0.9953 | 0.9960 | 0.9286 | 0.9750 | 0.9649 | promoted (no champion yet) |
| 2 | gradient boosting | 0.9912 | 0.9940 | 0.9048 | 1.0000 | 0.9649 | rejected |

The gate rejected version 2 with two reasons: "ROC AUC 0.9940 does not beat the champion's
0.9960 by 0.001" and "recall 0.9048 is lower than the champion's 0.9286". Version 1 kept the
`champion` alias.

The recall difference is one patient: 39 of 42 malignant cases caught against 38 of 42. On a
test set this small the ranking of the two models is not statistically meaningful. The run
shows that the gate works, and says little about which model is better.

### Drift simulation

```bash
.venv/bin/python -m mlplatform.simulate
```

Both scenarios send the 114 test rows through the API (version 1). In the shifted scenario
`mean_radius`, `mean_perimeter` and `mean_area` are multiplied by 1.3. That shift is synthetic,
made up to exercise the monitor. The noise threshold for 455 reference rows, 114 live rows
and ten bins is 0.238.

| Scenario | Status | Features flagged | Highest feature PSI | Score PSI | Mean predicted probability |
| --- | --- | --- | --- | --- | --- |
| baseline | ok | 0 of 30 | 0.221 (`mean_fractal_dimension`) | 0.027 | 0.353 |
| shifted | drift | 3 of 30 | 1.198 (`mean_radius`) | 0.007 | 0.385 |

In the shifted scenario the three flagged features were exactly the three that were changed:
`mean_radius` 1.198, `mean_perimeter` 1.177, `mean_area` 0.396.

Two observations from this run:

- On the unshifted rows, 8 of 30 features had a PSI of 0.1 or more, with a maximum of 0.221.
  With the conventional cut-off alone the monitor would have reported moderate drift on data
  drawn from the same source as the training set. This is the reason for the noise threshold.
- The score PSI did not react to the shift (0.007), although the mean predicted probability
  moved from 0.353 to 0.385. The cause has not been investigated. One guess is that most scores sit
  near 0 or 1 and stay in the same end bins, but that has not been checked. In this run, watching
  the model output alone would have missed an input shift that the feature-level PSI caught.

### Same flow over HTTP, without Docker

In a further run, `mlflow server` was started locally with the flags from `docker-compose.yml`
and the API with uvicorn. Both pipeline commands ran with `MLFLOW_TRACKING_URI` pointing at the
server, and `python -m mlplatform.simulate --url ...` ran against the API. The outcome was the same:
version 1 promoted, version 2 rejected, baseline `ok`, shifted `drift` with 3 of 30 features
flagged. The server answered 403 to a request with a `Host` header outside `--allowed-hosts`
and 200 for `mlflow:5000`, which is the name the containers use.

## Not run yet

- `docker compose up --build`. Needs a running Docker daemon and an image build that downloads
  several hundred MB of Python packages. The compose file passes `docker compose config -q`,
  and the same server flags and commands worked outside Docker (above), but the image has
  never been built and the containers have never been started. Volume permissions for the
  non-root user and the start-up ordering are untested.
- The `traffic` compose service (`--profile demo`). Same requirement.
- The GitHub Actions workflow. It runs once the repository is pushed to GitHub.
- Python 3.12. The CI matrix includes it; locally only 3.13.9 was run.
- The MLflow UI. Runs, tags and aliases were checked through the client API in the tests, but
  the UI has not been opened to look at them.

## Limitations

- The dataset has 569 rows. Metrics on 114 test rows are coarse (one malignant case is 2.4
  points of recall), and nothing here says how the model would do on patients from another
  hospital.
- Every gate decision reuses the same test split. That makes versions comparable, but after
  many candidates the champion is partly selected for that split. A real setup would rotate in
  fresh labelled data.
- The drift window lives in the API process's memory. It is lost on restart, and with several
  workers or replicas each one would have its own window.
- Drift is checked on inputs and scores only. There are no labels at serving time, so a drop in
  accuracy cannot be seen directly.
- PSI is computed per variable, so a change in how features relate to each other goes
  unnoticed if each one keeps its own distribution. With 30 features each tested at the 99%
  level, occasional false alarms are expected.
- The API has no authentication, and that includes `POST /model/reload`.
- MLflow runs on SQLite with one worker, which is fine for one user and no more.
- MLflow stores scikit-learn models with skops, and the pipeline explicitly marks
  `sklearn.tree._tree.Tree` as trusted so that gradient boosting can be saved. That is
  acceptable only because this project writes and reads its own model files.
- The decision threshold is fixed at 0.5. For a screening task it should be chosen from the
  cost of a missed case.

## Next steps

- Build and run the compose stack, then move the items above out of "Not run yet".
- Write request rows and predictions to a database so drift survives restarts and can be
  computed across replicas, and run the drift check on a schedule with an alert.
- Back MLflow with Postgres and an S3-compatible artifact store (MinIO locally).
- Replace the single test split in the gate with repeated cross-validation or a bootstrap
  interval, so a one-case difference no longer decides a promotion.
- Find out why the score PSI stayed flat under the input shift.
- Add a retraining trigger that starts the pipeline when drift is reported.

## License

MIT, see `LICENSE`.
