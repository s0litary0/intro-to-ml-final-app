"""Train 3 pipelines and save them to models/bundle.joblib."""
import joblib
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor

from preprocessing import TARGET, make_pipeline

df = pd.read_csv("data/garments_worker_productivity.csv")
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
    metrics[name] = {"R2": r2_score(y_test, pred), "MAE": mean_absolute_error(y_test, pred), "CV R2": cv}
    print(name, {k: round(v, 4) for k, v in metrics[name].items()})

joblib.dump({"models": pipelines, "metrics": metrics}, "models/bundle.joblib", compress=3)
