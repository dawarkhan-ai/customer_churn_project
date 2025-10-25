# ------------------------------
# src/model_training.py
# ------------------------------

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
import joblib

# ========== Step 1: Load Processed Data ==========
file_path = "data/processed_data.csv"
data = pd.read_csv(file_path)
print("✅ Processed data loaded!")

# ========== Step 2: Features & Target ==========
X = data.drop("Churn", axis=1)
y = data["Churn"]

# ========== Step 3: Train-Test Split ==========
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("✅ Train-test split done!")

# ========== Step 4: Feature Scaling ==========
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print("✅ Feature scaling done!")

# ========== Step 5: Logistic Regression ==========
lr = LogisticRegression()
lr.fit(X_train_scaled, y_train)
y_pred_lr = lr.predict(X_test_scaled)


print("\n--- Logistic Regression ---")
print("Accuracy:", accuracy_score(y_test, y_pred_lr))
print("Classification Report:\n", classification_report(y_test, y_pred_lr))

# ========== Step 6: Random Forest ==========
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train_scaled, y_train)
y_pred_rf = rf.predict(X_test_scaled)

print("\n--- Random Forest ---")
print("Accuracy:", accuracy_score(y_test, y_pred_rf))
print("Classification Report:\n", classification_report(y_test, y_pred_rf))

# ========== Step 7: ROC AUC ==========
roc_lr = roc_auc_score(y_test, y_pred_lr)
roc_rf = roc_auc_score(y_test, y_pred_rf)
print(f"\nROC AUC - Logistic Regression: {roc_lr:.3f}")
print(f"ROC AUC - Random Forest: {roc_rf:.3f}")

# ========== Step 8: Save Best Model ==========
# Assume Random Forest is better (usually high accuracy)
model_path = "models/churn_model.pkl"
scaler_path = "models/scaler.pkl"

joblib.dump(rf, model_path)
joblib.dump(scaler, scaler_path)

print(f"\n✅ Random Forest model saved at: {model_path}")
print(f"✅ Scaler saved at: {scaler_path}")
