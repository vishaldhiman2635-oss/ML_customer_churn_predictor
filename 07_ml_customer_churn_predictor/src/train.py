import json
from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_COLS = ["tenure", "monthly_charges", "total_charges", "support_tickets"]
CATEGORICAL_COLS = ["contract", "internet_service", "paperless_billing"]


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLS),
    ])


def train_and_select(data_path: str = "data/telco_churn.csv"):
    df = pd.read_csv(data_path)
    X = df[NUMERIC_COLS + CATEGORICAL_COLS]
    y = df["churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    candidates = {
        "logistic_regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "random_forest": RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42),
        "gradient_boosting": GradientBoostingClassifier(n_estimators=150, learning_rate=0.06, random_state=42),
    }

    best_name, best_auc, best_pipe = None, -1.0, None
    metrics = {}

    for name, clf in candidates.items():
        pipe = Pipeline([("prep", build_preprocessor()), ("clf", clf)])
        pipe.fit(X_train, y_train)
        probs = pipe.predict_proba(X_test)[:, 1]
        preds = pipe.predict(X_test)
        auc = roc_auc_score(y_test, probs)
        f1 = f1_score(y_test, preds)
        metrics[name] = {"roc_auc": round(auc, 4), "f1": round(f1, 4)}
        print(f"[{name}] ROC-AUC={auc:.4f} | F1={f1:.4f}")
        if auc > best_auc:
            best_name, best_auc, best_pipe = name, auc, pipe

    Path("models").mkdir(exist_ok=True)
    joblib.dump(best_pipe, "models/churn_pipeline.joblib")
    Path("models/metrics.json").write_text(json.dumps({"best_model": best_name, "results": metrics}, indent=2))
    print(f"\nSaved best model: {best_name} (ROC-AUC={best_auc:.4f})")
    print(classification_report(y_test, best_pipe.predict(X_test)))


if __name__ == "__main__":
    train_and_select()
