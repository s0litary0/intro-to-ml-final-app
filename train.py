"""Train 3 pipelines and save them to models/bundle.joblib.

The app never runs this file. It only loads the saved bundle.
Run it again only if you change the preprocessing or the models.
"""
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor

from preprocessing import TARGET, make_pipeline

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "garments_worker_productivity.csv"
BUNDLE = ROOT / "models" / "bundle.joblib"

if not DATA.exists():
    raise SystemExit(
        f"Dataset not found at {DATA}.\n"
        "Download 'Productivity Prediction of Garment Employees' (UCI #597) from\n"
        "https://archive.ics.uci.edu/dataset/597 and put the CSV in the data/ folder."
    )

df = pd.read_csv(DATA)
X, y = df.drop(columns=[TARGET]), df[TARGET]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

models = {
    "KNN": KNeighborsRegressor(n_neighbors=5),
    "Decision Tree": DecisionTreeRegressor(max_depth=5, random_state=42),
    "Linear Regression": LinearRegression(),
}
pipelines, metrics = {}, {}
for name, model in models.items():
    pipe = make_pipeline(model)
    cv = cross_val_score(pipe, X_train, y_train, cv=5).mean()
    pred = pipe.fit(X_train, y_train).predict(X_test)
    pipelines[name] = pipe
    metrics[name] = {
        "R2": r2_score(y_test, pred),
        "RMSE": root_mean_squared_error(y_test, pred),
        "MAE": mean_absolute_error(y_test, pred),
        "CV R2": cv,
    }
    print(name, {k: round(v, 4) for k, v in metrics[name].items()})

BUNDLE.parent.mkdir(exist_ok=True)
joblib.dump({"models": pipelines, "metrics": metrics}, BUNDLE, compress=3)
print(f"Saved {BUNDLE} with scikit-learn {sklearn.__version__}.")
print("Keep the same scikit-learn version in requirements.txt.")
