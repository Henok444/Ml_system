# Ml_system

A hands-on machine learning lab. Classic algorithms are first written **from
scratch in NumPy** (gradient descent, the normal equation, Gini splits, bootstrap
sampling), then rebuilt with **scikit-learn** and wrapped in **pipelines**. Each
algorithm has its own experiments, notes and a `results.md` with numbers from
real runs.

## What this repo demonstrates

- **The maths, implemented by hand.** Linear regression three ways (normal
  equation, batch GD, SGD), logistic regression with gradient descent on binary
  cross-entropy, L2-regularized logistic regression, and a recursive Gini
  decision tree. None of these use a library model.
- **Debugging from first principles.** The from-scratch logistic regression was
  stuck because the intercept column was added *before* standard scaling. Its
  standard deviation is zero, so scaling turned it into zeros. That was found
  and fixed (see `experiments/logistic_regression/results.md`). The decision
  tree's label-shape bug is written up the same way.
- **Honest experiment logs.** Results that look bad stay in the logs (for
  example, batch GD stalling at R² 0.15, or regularized logistic regression
  getting worse with more iterations), together with the likely cause.
- **From prototype to service.** A small FastAPI service (`api/`) serves a
  Random Forest crop-recommendation model and has smoke tests.

## Experiment results

Every number below is copied from the `results.md` / `notes.md` file it links to.
The breast-cancer rows were re-run for this README and gave the same numbers.
The other rows need the gitignored CSV files (see [Data](#data)).

| Experiment | Dataset | Setup | Result | Source |
|---|---|---|---|---|
| Linear regression: normal equation (from scratch) | turbine CSV | closed form, scaled features, 80/20 split | Train R² **0.9999** | [results](experiments/linear_regression/results.md) |
| Linear regression: batch GD learning rate (from scratch) | turbine CSV | 1000 epochs, lr ∈ {0.001, 0.01, 0.1} | Train R² −0.055 / 0.1516 / 0.1516: GD stalls far below the normal equation | [results](experiments/linear_regression/results.md) |
| Linear regression: SGD (from scratch) | turbine CSV | 1 epoch, lr 0.01, no seed | Train R² ≈ 0.13 (varies by run) | [results](experiments/linear_regression/results.md) |
| Logistic regression: GD (from scratch) | Social_Network_Ads | lr 0.01, after the intercept-scaling fix | Train acc **0.7875**, test acc **0.7375** | [results](experiments/logistic_regression/results.md) |
| Logistic regression: sklearn pipeline | breast cancer (sklearn) | StandardScaler + LogisticRegression, 80/20, seed 42 | Test acc **0.9737** (re-run ✔) | [results](experiments/logistic_regression/results.md) |
| Regularized logistic regression (from scratch, L2) | Social_Network_Ads | lr 0.01, λ = 1, 1 → 100 000 iterations | Test acc 0.7375 → 0.6500 as iterations grow (likely an unscaled penalty term; see notes) | [results](experiments/regularized_logistic_regression/results.md) |
| Decision tree (from scratch) | Social_Network_Ads | Gini, max depth 3, 80/20, seed 42 | Test acc **0.9** | [results](experiments/decsion_tree/results.md) |
| Polynomial regression: degree sweep | DailyDelhiClimateTest | degrees 2–19, StandardScaler + PolynomialFeatures + LinearRegression | Best degree **8** (chosen on test R²; there is no separate validation split) | [results](experiments/Polynomial_regression/results.md) |
| SVM: GridSearchCV | breast cancer (sklearn) | C ∈ {0.1, 1, 10, 100}, γ ∈ {1 … 0.001}, rbf, 5-fold CV | Best C = 10, γ = 0.01; CV acc 0.9736; test acc **0.9825** (re-run ✔) | [notes](experiments/svm/notes.md) |
| SVM: manual C sweep | breast cancer (sklearn) | rbf, γ = 0.01 | C = 0.1: 0.9649, C = 1: 0.9649, **C = 10: 0.9825**, C = 100: 0.9561 (re-run ✔) | [notes](experiments/svm/notes.md) |

The logistic regression numbers come from two different datasets (Social_Network_Ads
for the from-scratch model, breast cancer for the sklearn baseline), so the two
accuracies cannot be compared directly.

## What is implemented

The status of each algorithm, checked against the files in `models/`:

| Algorithm | From scratch (`variants/`) | scikit-learn (`sklearn/`) | Pipeline (`pipeline/`) | Notes |
|---|:---:|:---:|:---:|:---:|
| Linear regression | ✅ batch GD, normal equation, SGD | ⚠️ imports a missing `load_turbine` helper | ⚠️ same missing helper | ✅ |
| Logistic regression | ✅ GD on binary cross-entropy | ✅ | ✅ | empty |
| Regularized logistic regression | ✅ L2 penalty | ✅ | ✅ | empty |
| Decision tree | ✅ level 0 → level 1 → full Gini tree | ✅ | ✅ | ✅ |
| Random forest | ✅ bootstrap + majority vote (sklearn trees as base learners) | ✅ incl. GridSearchCV | — | empty |
| Polynomial regression | sketch only (`feature_e.py`) | — | ✅ | 1 line |
| SVM | — | ✅ | file is empty | ✅ concept + sklearn notes |
| Bagging | — | ✅ `BaggingClassifier` | — | — |
| AdaBoost / Gradient boosting | — | ✅ AdaBoost; ⚠️ gradient boosting script crashes | — | empty |
| XGBoost | — | file is empty (used in the notebook instead) | — | — |
| KNN | — | — | — | empty (planned) |

## Repository structure

Folder names are shown as they are on disk. A few have typos (`decsion_tree`,
`polynomial_regressio`), but scripts import these paths, so they were not renamed.

```
models/                         Algorithms at up to three levels
  linear_regression/            variants/ (batch_gd, normal_equation, stochastic_gd), sklearn/, pipeline/
  logistic_regression/          variants/log_gd.py, sklearn/, pipeline/
  regularized_logistic_regression/
  decision_tree/                variants/ level_0 → level_1 → simple_decision_tree, sklearn/, pipeline/
  Random_forest/                variants/ (from scratch), sklearn/
  polynomial_regressio/         variants/, pipeline/
  svm/                          concept notes, sklearn/, pipeline/
  bagging/  boosting/  XG_boost/  KNN/
experiments/                    Experiment scripts + results.md for each algorithm
  linear_regression/  logistic_regression/  regularized_logistic_regression/
  decsion_tree/  Polynomial_regression/  svm/
utils/                          Data loaders, plotting helper
configs/                        Config file
api/                            FastAPI crop-recommendation service + smoke tests
notebooks/                      Ensemble learning for precision agriculture (RF vs XGBoost)
reports/                        Project write-up
```

## Data

Datasets are **not committed** (see `.gitignore`). The experiment scripts load
them from a `datasets/` folder at the repo root, using paths relative to the
working directory:

| File to place | Used by | Source |
|---|---|---|
| `datasets/linear_regression/turbine_5yr_complex_data.csv` | linear regression experiments (columns 2 → 3) | The source was not recorded in this repo. |
| `datasets/classification/raw/Social_Network_Ads.csv` | logistic, regularized logistic and decision tree experiments (column 1 → 2) | The public "Social Network Ads" CSV, commonly shared on Kaggle. The exact source URL was not recorded. |
| `datasets/linear_regression/DailyDelhiClimateTest.csv` | polynomial regression (columns 2 → 3) | The test file from the public Kaggle "Daily Climate time series data" (Delhi) dataset. The exact source URL was not recorded. |
| `Crop_recommendation.csv` | `notebooks/Practical_Ensemble_Learning_Precision_Agriculture.ipynb` (reads `/Crop_recommendation.csv`) | The public "Crop Recommendation" dataset (2,200 rows, 22 crops), commonly shared on Kaggle. The exact source URL was not recorded. |
| none | SVM, sklearn logistic baseline, bagging, boosting, random forest | `load_breast_cancer()` / `load_iris()` ship with scikit-learn. |

## Featured project: ensemble learning for precision agriculture

`notebooks/Practical_Ensemble_Learning_Precision_Agriculture.ipynb` compares a
Random Forest and XGBoost (both tuned with GridSearchCV, scored on weighted F1)
for crop recommendation. The dataset has 2,200 rows, 7 soil and climate features
and 22 crops, and the test split has 440 rows. SHAP is used to explain the models.
The numbers below are from the notebook outputs:

| Model | Best params (GridSearchCV) | CV weighted F1 | Test weighted F1 | Test accuracy |
|---|---|---|---|---|
| Random Forest | `max_depth=10`, `n_estimators=300` | 0.9949 | **0.9932** | 0.99 |
| XGBoost | `learning_rate=0.1`, `gamma=0.1` (early stopping at 165 trees) | 0.9914 | 0.9885 | 0.99 |

- Full project repo: [crop-recommendation-ensemble](https://github.com/Henok444/crop-recommendation-ensemble)
- Production API repo: [crop-recommendation-api](https://github.com/Henok444/crop-recommendation-api)
- Report (PDF): [GitHub Release `reports-v1`](https://github.com/Henok444/Ml_system/releases/tag/reports-v1)

## Crop recommendation API (`api/`)

`api/crop_model.pkl` (about 7 MB) is the only model file in the repo. It is
committed because the API loads it at startup. It is a scikit-learn
`RandomForestClassifier` (`n_estimators=200`, `max_depth=None`) saved with
scikit-learn 1.9.0. Those settings differ from the notebook's GridSearchCV
winner above, so the notebook's F1 scores do not strictly apply to this file.

```bash
cd api
pip install -r requirements.txt
uvicorn app:app --reload          # open http://127.0.0.1:8000/docs
```

Example request: `POST /predict?N=90&P=42&K=43&temperature=20.8&humidity=82.0&ph=6.5&rainfall=202.9`
returns `{"recommended_crop": "rice"}`.

Smoke tests (from the repo root):

```bash
pip install -r api/requirements.txt pytest httpx
python -m pytest -q api
```

## How to run the experiments

```bash
pip install -r requirements.txt
# place the CSV files listed under "Data", then run from the repo root:
PYTHONPATH=. python experiments/svm/sklearn/exp_01_tuning_parameter_GridSearchCV.py   # no download needed
PYTHONPATH=. python experiments/linear_regression/exp_01_testing_NE_model.py          # needs the turbine CSV
```

## Known issues

- `models/linear_regression/sklearn/` and `pipeline/` import `load_turbine`,
  which does not exist in `utils/data_loader.py`.
- `models/boosting/gradient_boosting/grad_boost.py` raises
  `ValueError: Per-column arrays must each be 1-dimensional`.
- `models/XG_boost/xg_boost.py` and `models/svm/pipeline/svm_pip.py` are empty,
  and `models/polynomial_regressio/variants/feature_e.py` is an unfinished sketch.

## Built with

Python · NumPy · pandas · Matplotlib · scikit-learn · XGBoost · SHAP · FastAPI

## License

[MIT](LICENSE)
