"""All preprocessing from Week 2 as a scikit-learn Pipeline."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

CATEGORIES = {
    "department": ["finishing", "sewing"],
    "day": ["Monday", "Saturday", "Sunday", "Thursday", "Tuesday", "Wednesday"],
    "quarter": ["Quarter1", "Quarter2", "Quarter3", "Quarter4", "Quarter5"],
    "team": list(range(1, 13)),
}
SCALE_COLS = ["targeted_productivity", "smv", "over_time", "idle_time", "idle_men",
              "no_of_style_change", "no_of_workers", "month", "log_incentive", "log_wip"]
FLAG_COLS = ["wip_missing", "had_idle"]
TARGET = "actual_productivity"


def engineer_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Clean department names and create new features."""
    df = raw.copy()
    df["department"] = df["department"].str.strip().replace("sweing", "sewing")
    df["month"] = pd.to_datetime(df["date"], format="%m/%d/%Y").dt.month
    df["wip_missing"] = df["wip"].isnull().astype(int)
    df["log_wip"] = np.log1p(df["wip"].fillna(0))
    df["log_incentive"] = np.log1p(df["incentive"])
    df["had_idle"] = (df["idle_time"] > 0).astype(int)
    return df.drop(columns=["date", "wip", "incentive"])


def make_pipeline(model) -> Pipeline:
    """Wrap a model with feature engineering, scaling and one-hot encoding.

    The pipeline takes raw columns from the CSV, so the app can pass user input
    as is. The scaler is fitted only on the data given to fit().
    """
    encode_scale = ColumnTransformer(
        [("num", StandardScaler(), SCALE_COLS),
         ("flag", "passthrough", FLAG_COLS),
         ("cat", OneHotEncoder(categories=list(CATEGORIES.values()), drop="first",
                               sparse_output=False), list(CATEGORIES))],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")
    return Pipeline([("features", FunctionTransformer(engineer_features)),
                     ("encode_scale", encode_scale),
                     ("model", model)])
