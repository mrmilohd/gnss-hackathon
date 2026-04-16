import pandas as pd
import xgboost as xgb
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    roc_auc_score, average_precision_score, log_loss,
    brier_score_loss, matthews_corrcoef, cohen_kappa_score
)
import os

def main():
    # File paths
    base_dir = r'c:\Users\Aaditya\OneDrive\Desktop\GNSS Hackathon Repo\IIT-D GNSS Hackathon'
    train_path = os.path.join(base_dir, 'train_split_70.csv')
    val_path = os.path.join(base_dir, 'val_split_30.csv')

    print("Loading datasets...")
    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)

    # Prepare features (X) and target (y)
    X_train = train_df.drop(columns=['Output'])
    y_train = train_df['Output']

    X_val = val_df.drop(columns=['Output'])
    y_val = val_df['Output']

    print("Training model...")
    model = xgb.XGBClassifier(
        objective='binary:logistic',
        eval_metric='logloss',
        random_state=42,
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1
    )
    model.fit(X_train, y_train)

    print("Predicting...")
    # Get standard label predictions and continuous probability predictions
    y_pred = model.predict(X_val)
    y_pred_proba = model.predict_proba(X_val)[:, 1]

    print("\n" + "="*45)
    print("      COMPREHENSIVE EVALUATION METRICS     ")
    print("="*45)
    
    # 1. Standard Area under Curve and Loss metrics
    print("\n--- Probability/Loss Metrics ---")
    print(f"ROC AUC Score:             {roc_auc_score(y_val, y_pred_proba):.4f}")
    print(f"PR AUC (Avg Precision):    {average_precision_score(y_val, y_pred_proba):.4f}")
    print(f"Log Loss:                  {log_loss(y_val, y_pred_proba):.4f}")
    print(f"Brier Score Loss:          {brier_score_loss(y_val, y_pred_proba):.4f}")
    
    # 2. General Classifier metrics
    print("\n--- General Classification Metrics ---")
    print(f"Accuracy:                  {accuracy_score(y_val, y_pred):.4f}")
    print(f"Matthews Corrcoef (MCC):   {matthews_corrcoef(y_val, y_pred):.4f}")
    print(f"Cohen's Kappa Score:       {cohen_kappa_score(y_val, y_pred):.4f}")
    
    # 3. Detailed class-based reporting
    print("\n--- Classification Report ---")
    print(classification_report(y_val, y_pred))
    
    # 4. Matrix Breakdown
    print("--- Confusion Matrix Breakdown ---")
    cm = confusion_matrix(y_val, y_pred)
    print(f"True Negatives  (0->0):  {cm[0][0]}")
    print(f"False Positives (0->1):  {cm[0][1]}  <-- Type I Errors")
    print(f"False Negatives (1->0):  {cm[1][0]}  <-- Type II Errors")
    print(f"True Positives  (1->1):  {cm[1][1]}")
    print("=============================================\n")

if __name__ == "__main__":
    main()
