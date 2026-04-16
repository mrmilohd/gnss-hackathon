import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC


BASE_DIR = Path(r"C:\Users\Aaditya\OneDrive\Desktop\GNSS Hackathon Repo\IIT-D GNSS Hackathon")


def build_preprocessor(df: pd.DataFrame, feature_cols: list[str]) -> ColumnTransformer:
    categorical_cols = [c for c in feature_cols if df[c].dtype == "object"]
    numeric_cols = [c for c in feature_cols if c not in categorical_cols]

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_cols),
            ("cat", categorical_pipeline, categorical_cols),
        ]
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train SVM model for GNSS spoof detection.")
    parser.add_argument("--features", default=str(BASE_DIR / "test.csv"), help="Path to feature CSV.")
    parser.add_argument("--labels", default=str(BASE_DIR / "submission_format.csv"), help="Path to label CSV.")
    parser.add_argument("--output-model", default=str(BASE_DIR / "models" / "svm_model.joblib"), help="Model output path.")
    parser.add_argument("--output-metrics", default=str(BASE_DIR / "models" / "train_metrics.json"), help="Metrics output path.")
    parser.add_argument("--test-size", type=float, default=0.2, help="Validation split fraction.")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed.")
    parser.add_argument("--kernel", default="rbf", choices=["linear", "rbf", "poly", "sigmoid"], help="SVM kernel.")
    parser.add_argument("--c", type=float, default=1.0, help="Regularization parameter C.")
    parser.add_argument("--gamma", default="scale", help="Kernel coefficient for rbf/poly/sigmoid.")
    parser.add_argument("--save-merged-train", default=str(BASE_DIR / "models" / "merged_training_data.csv"), help="Optional merged training snapshot.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    features_path = Path(args.features)
    labels_path = Path(args.labels)
    model_path = Path(args.output_model)
    metrics_path = Path(args.output_metrics)
    merged_snapshot_path = Path(args.save_merged_train)

    if not features_path.exists():
        raise FileNotFoundError(f"Feature CSV not found: {features_path}")
    if not labels_path.exists():
        raise FileNotFoundError(f"Label CSV not found: {labels_path}")

    feature_df = pd.read_csv(features_path)
    label_df = pd.read_csv(labels_path)

    required_label_cols = {"time", "spoofed"}
    missing_label_cols = required_label_cols - set(label_df.columns)
    if missing_label_cols:
        raise ValueError(f"Label CSV missing required columns: {sorted(missing_label_cols)}")

    # Keep one label per timestamp, then broadcast labels to channel rows via merge.
    label_df = label_df[["time", "spoofed"]].drop_duplicates(subset=["time"])
    merged = feature_df.merge(label_df, on="time", how="left")

    train_df = merged.dropna(subset=["spoofed"]).copy()
    if train_df.empty:
        raise ValueError(
            "No labeled rows after merging feature and label CSVs. "
            "Check that time values overlap between files."
        )

    train_df["spoofed"] = train_df["spoofed"].astype(int)

    feature_cols = [c for c in train_df.columns if c not in {"spoofed"}]
    X = train_df[feature_cols]
    y = train_df["spoofed"]

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=args.test_size,
        random_state=args.random_state,
        stratify=y if y.nunique() > 1 else None,
    )

    preprocessor = build_preprocessor(train_df, feature_cols)
    svm = SVC(
        kernel=args.kernel,
        C=args.c,
        gamma=args.gamma,
        class_weight="balanced",
        probability=True,
        random_state=args.random_state,
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("svm", svm),
        ]
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_val)
    y_prob = model.predict_proba(X_val)[:, 1]

    metrics = {
        "accuracy": float(accuracy_score(y_val, y_pred)),
        "precision": float(precision_score(y_val, y_pred, zero_division=0)),
        "recall": float(recall_score(y_val, y_pred, zero_division=0)),
        "f1": float(f1_score(y_val, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_val, y_prob)) if y_val.nunique() > 1 else None,
        "n_train_rows": int(X_train.shape[0]),
        "n_val_rows": int(X_val.shape[0]),
        "feature_columns": feature_cols,
    }

    model_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    merged_snapshot_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, model_path)
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    train_df.to_csv(merged_snapshot_path, index=False)

    print(f"Saved model to: {model_path}")
    print(f"Saved metrics to: {metrics_path}")
    print(f"Saved merged training data to: {merged_snapshot_path}")
    print("Validation metrics:")
    for k, v in metrics.items():
        if k == "feature_columns":
            continue
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
