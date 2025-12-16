# #--------------------1---------------------------  
#       # ------------------------------
#       # src/model_training.py
#       # ------------------------------

# import pandas as pd
# from sklearn.model_selection import train_test_split
# from sklearn.preprocessing import StandardScaler
# from sklearn.linear_model import LogisticRegression
# from sklearn.ensemble import RandomForestClassifier
# from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
# import joblib

# # ======== NEW: XGBoost ========
# from xgboost import XGBClassifier

# # ========== Step 1: Load Processed Data ==========
# file_path = "data/processed_data.csv"
# data = pd.read_csv(file_path)
# print("✅ Processed data loaded!")

# # ========== Step 2: Features & Target ==========
# X = data.drop("Churn", axis=1)
# y = data["Churn"]

# # ========== Step 3: Train-Test Split ==========
# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# print("✅ Train-test split done!")

# # ========== Step 4: Feature Scaling ==========
# scaler = StandardScaler()
# X_train_scaled = scaler.fit_transform(X_train)
# X_test_scaled = scaler.transform(X_test)
# print("✅ Feature scaling done!")

# # ========== Step 5: Logistic Regression ==========
# lr = LogisticRegression()
# lr.fit(X_train_scaled, y_train)
# y_pred_lr = lr.predict(X_test_scaled)

# print("\n--- Logistic Regression ---")
# print("Accuracy:", accuracy_score(y_test, y_pred_lr))
# print("Classification Report:\n", classification_report(y_test, y_pred_lr))

# # ========== Step 6: Random Forest ==========
# rf = RandomForestClassifier(n_estimators=100, random_state=42)
# rf.fit(X_train_scaled, y_train)
# y_pred_rf = rf.predict(X_test_scaled)

# print("\n--- Random Forest ---")
# print("Accuracy:", accuracy_score(y_test, y_pred_rf))
# print("Classification Report:\n", classification_report(y_test, y_pred_rf))

# # ========== Step 7: XGBoost ==========
# xgb = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
# xgb.fit(X_train_scaled, y_train)
# y_pred_xgb = xgb.predict(X_test_scaled)

# print("\n--- XGBoost ---")
# print("Accuracy:", accuracy_score(y_test, y_pred_xgb))
# print("Classification Report:\n", classification_report(y_test, y_pred_xgb))

# # ========== Step 8: ROC AUC ==========
# roc_lr = roc_auc_score(y_test, y_pred_lr)
# roc_rf = roc_auc_score(y_test, y_pred_rf)
# roc_xgb = roc_auc_score(y_test, y_pred_xgb)

# print(f"\nROC AUC - Logistic Regression: {roc_lr:.3f}")
# print(f"ROC AUC - Random Forest: {roc_rf:.3f}")
# print(f"ROC AUC - XGBoost: {roc_xgb:.3f}")

# # ========== Step 9: Save Best Model ==========
# # Decide which model is best (here assuming XGBoost for example)
# best_model = xgb  # change if RF is better
# model_path = "models/churn_model.pkl"
# scaler_path = "models/scaler.pkl"

# joblib.dump(best_model, model_path)
# joblib.dump(scaler, scaler_path)

# print(f"\n✅ Best model saved at: {model_path}")
# print(f"✅ Scaler saved at: {scaler_path}")


#-------------------------2----------------------
# ------------------------------
# src/model_training_final.py
# ------------------------------

import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, roc_auc_score
import joblib
from imblearn.over_sampling import SMOTE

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

# ========== Step 5: Handle Imbalanced Data ==========
smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train_scaled, y_train)
print("✅ SMOTE applied on training data!")

# ========== Step 6: Logistic Regression ==========
lr = LogisticRegression(class_weight='balanced', random_state=42)
lr.fit(X_train_res, y_train_res)
y_prob_lr = lr.predict_proba(X_test_scaled)[:,1]
threshold = 0.3  # tune threshold for recall
y_pred_lr = (y_prob_lr > threshold).astype(int)

print("\n--- Logistic Regression (Threshold tuned) ---")
print(classification_report(y_test, y_pred_lr))
print("ROC-AUC:", roc_auc_score(y_test, y_pred_lr))

# ========== Step 7: Random Forest Hyperparameter Tuning ==========
rf = RandomForestClassifier(random_state=42, class_weight='balanced')
param_grid_rf = {
    'n_estimators': [100, 200],
    'max_depth': [5, 10, None],
    'min_samples_split': [2, 5],
    'min_samples_leaf': [1, 2]
}

grid_rf = GridSearchCV(rf, param_grid_rf, scoring='f1', cv=3, n_jobs=-1, verbose=1)
grid_rf.fit(X_train_res, y_train_res)

best_rf = grid_rf.best_estimator_
y_pred_rf = best_rf.predict(X_test_scaled)

print("\n--- Random Forest (GridSearchCV) ---")
print("Best Params:", grid_rf.best_params_)
print(classification_report(y_test, y_pred_rf))
print("ROC-AUC:", roc_auc_score(y_test, y_pred_rf))

# ========== Step 8: XGBoost Hyperparameter Tuning ==========
xgb = XGBClassifier(random_state=42, eval_metric='logloss', use_label_encoder=False)
param_grid_xgb = {
    'n_estimators': [100, 200],
    'max_depth': [3, 5],
    'learning_rate': [0.01, 0.1],
    'subsample': [0.7, 1.0],
    'colsample_bytree': [0.7, 1.0]
}

grid_xgb = GridSearchCV(xgb, param_grid_xgb, scoring='f1', cv=3, n_jobs=-1, verbose=1)
grid_xgb.fit(X_train_res, y_train_res)

best_xgb = grid_xgb.best_estimator_
y_pred_xgb = best_xgb.predict(X_test_scaled)

print("\n--- XGBoost (GridSearchCV) ---")
print("Best Params:", grid_xgb.best_params_)
print(classification_report(y_test, y_pred_xgb))
print("ROC-AUC:", roc_auc_score(y_test, y_pred_xgb))

# ========== Step 9: Save Best Model ==========
# Compare recall/F1 manually and choose
best_model = best_xgb  # change if Logistic or RF better
model_path = "models/churn_model.pkl"
scaler_path = "models/scaler.pkl"

joblib.dump(best_model, model_path)
joblib.dump(scaler, scaler_path)
print(f"\n✅ Best model saved at: {model_path}")
print(f"✅ Scaler saved at: {scaler_path}")

