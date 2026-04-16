import pandas as pd
import xgboost as xgb
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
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

    print(f"Training data shape: {X_train.shape}")
    print(f"Validation data shape: {X_val.shape}")

    print("\nTraining XGBoost configuration...")
    # Initialize gradient boosting classifier for binary attributes
    model = xgb.XGBClassifier(
        objective='binary:logistic',
        eval_metric='logloss',
        random_state=42,
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1
    )

    # Train model
    model.fit(X_train, y_train)
    print("Training complete.")

    print("\nEvaluating against validation constraints...")
    # Test on validation split
    y_pred = model.predict(X_val)

    # Metrics
    acc = accuracy_score(y_val, y_pred)
    print("-" * 30)
    print(f"Accuracy: {acc:.4f}\n")
    
    print("Classification Report:")
    print(classification_report(y_val, y_pred))
    
    print("Confusion Matrix:")
    print(confusion_matrix(y_val, y_pred))

if __name__ == "__main__":
    main()