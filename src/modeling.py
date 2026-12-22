"""Predictive models for the 506-film box-office dataset.

Task A (regression)    : predict `Collection`.
Task B (classification): predict `Start_Tech_Oscar` (does the film win a technical Oscar?).

Everything is evaluated with 5-fold cross-validation on the *training* split and
finally on a held-out 20% test split, so the numbers are not flattered by tuning.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (AdaBoostClassifier, AdaBoostRegressor, GradientBoostingClassifier, GradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import StratifiedKFold, KFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from .config import RANDOM_STATE as RS


def make_X(df: pd.DataFrame, target: str, drop_extra=()) -> pd.DataFrame:
    return pd.get_dummies(df.drop(columns=[target, *drop_extra]), columns=["Genre"], drop_first=True)


def regression_models() -> dict:
    return {
        "Baseline (mean)": DummyRegressor(),
        "Linear": make_pipeline(StandardScaler(), LinearRegression()),
        "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=10)),
        "Decision tree": DecisionTreeRegressor(max_depth=5, min_samples_leaf=10, random_state=RS),
        "Random forest": RandomForestRegressor(400, min_samples_leaf=2, random_state=RS, n_jobs=-1),
        "AdaBoost": AdaBoostRegressor(estimator=DecisionTreeRegressor(max_depth=4), n_estimators=200,
                                      learning_rate=0.5, random_state=RS),
        "Gradient boosting": GradientBoostingRegressor(n_estimators=300, learning_rate=0.05, max_depth=3,
                                                       subsample=0.8, random_state=RS),
    }


def classification_models() -> dict:
    return {
        "Baseline (majority)": DummyClassifier(strategy="most_frequent"),
        "Logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "Decision tree": DecisionTreeClassifier(max_depth=4, min_samples_leaf=10, random_state=RS),
        "Random forest": RandomForestClassifier(400, min_samples_leaf=3, random_state=RS, n_jobs=-1),
        "AdaBoost": AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=3), n_estimators=200,
                                       learning_rate=0.5, random_state=RS),
        "Gradient boosting": GradientBoostingClassifier(n_estimators=200, learning_rate=0.05, max_depth=2,
                                                        random_state=RS),
    }


def run_regression(df: pd.DataFrame) -> dict:
    X, y = make_X(df, "Collection"), df["Collection"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=RS)
    cv = KFold(5, shuffle=True, random_state=RS)
    rows, fitted = [], {}
    for name, m in regression_models().items():
        cv_r2 = cross_val_score(m, Xtr, ytr, cv=cv, scoring="r2")
        m.fit(Xtr, ytr)
        p = m.predict(Xte)
        rows.append({"model": name, "cv_r2": cv_r2.mean(), "cv_r2_std": cv_r2.std(),
                     "test_r2": r2_score(yte, p), "test_mae": mean_absolute_error(yte, p),
                     "test_rmse": mean_squared_error(yte, p) ** 0.5})
        fitted[name] = m
    table = pd.DataFrame(rows).set_index("model").round(3)
    best = table.drop(index="Baseline (mean)")["cv_r2"].idxmax()
    perm = permutation_importance(fitted[best], Xte, yte, n_repeats=20, random_state=RS, scoring="r2")
    importance = pd.Series(perm.importances_mean, X.columns).sort_values(ascending=False)
    return {"table": table, "best": best, "model": fitted[best], "X_test": Xte, "y_test": yte,
            "pred": fitted[best].predict(Xte), "importance": importance}


def run_classification(df: pd.DataFrame) -> dict:
    X, y = make_X(df, "Start_Tech_Oscar"), df["Start_Tech_Oscar"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=RS, stratify=y)
    cv = StratifiedKFold(5, shuffle=True, random_state=RS)
    rows = []
    for name, m in classification_models().items():
        acc = cross_val_score(m, Xtr, ytr, cv=cv, scoring="accuracy")
        auc = cross_val_score(m, Xtr, ytr, cv=cv, scoring="roc_auc") if "Baseline" not in name else np.array([0.5])
        m.fit(Xtr, ytr)
        rows.append({"model": name, "cv_accuracy": acc.mean(), "cv_auc": auc.mean(),
                     "test_accuracy": m.score(Xte, yte)})
    return {"table": pd.DataFrame(rows).set_index("model").round(3), "positive_rate": float(y.mean())}
