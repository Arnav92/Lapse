# -*- coding: utf-8 -*-
"""
Created on Thu Jan  2 11:09:59 2025

@author: clnne2k
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer, precision_recall_curve, f1_score, confusion_matrix, ConfusionMatrixDisplay, accuracy_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import matplotlib.pyplot as plt
import statsmodels.api as sm
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, KFold
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.utils.class_weight import compute_class_weight
from torchmetrics.functional import mean_absolute_percentage_error
from xgboost import XGBClassifier

import matplotlib as mpl
mpl.use('TkAgg')

# ---------------------------
# Load dataset (fixed CSV parsing)
# ---------------------------
file_path = 'D:/TUM/Semesters/Semester 5/Project Study (Allianz)/Pre-contract/Mock_Data.csv'  # Replace with your actual file path

# The sample csv uses commas as separators and '.' as decimal point.
# Use index_col=0 because your sample has a leading unnamed index column.
df = pd.read_csv(file_path, sep=',', decimal='.', index_col=0, keep_default_na=False)

# Normalize column names to lowercase underscored form (simplifies matching)
df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_')

# Map common CSV column names to the names your code expects
col_map = {
    'pol_id': 'Policy_ID',
    'pol id': 'Policy_ID',
    'pol id': 'Policy_ID',
    'polid': 'Policy_ID',
    'sex': 'GENDER',
    'distribution_channel': 'DISTRIBUTION_CHANNEL',
    'occupation_class': 'OCCUPATION_Class',
    'completed_contract_years': 'Completed_Contract_Year',
    'completed_contract_year': 'Completed_Contract_Year',
    'time_step': 'time_step',
    'time step': 'time_step',
    'single_premium': 'PM_TOT',  # map to PM_TOT if relevant
    'single_premium': 'PM_TOT',
    'single_premium_amount': 'PM_TOT',
    'singlepremium': 'PM_TOT',
    'total_amount_payment': 'Total_amount_payment',
    'eur_ratio': 'EUR_Ratio',
    'lapse_status': 'Lapse Status',
    'lapse status': 'Lapse Status',
    'lapse_probability': 'lapse probability',
    'lapse probability': 'lapse probability',
    'age': 'age'
}

# Create the expected-named columns if possible
for lower_name, expected_name in col_map.items():
    if lower_name in df.columns and expected_name not in df.columns:
        df[expected_name] = df[lower_name]

# If we have a 'time_step' column, create a Year column
if 'time_step' in df.columns:
    try:
        df['Year'] = pd.to_datetime(df['time_step']).dt.year
    except Exception:
        # if parsing fails, try extracting first 4 characters
        df['Year'] = df['time_step'].astype(str).str[:4].replace('', np.nan).astype(float)

# If we have completed_contract_years use it
if 'completed_contract_years' in df.columns and 'Completed_Contract_Year' not in df.columns:
    df['Completed_Contract_Year'] = df['completed_contract_years']

# If single_premium is present map to PM_TOT and Total_amount_payment (best effort)
if 'single_premium' in df.columns:
    if 'PM_TOT' not in df.columns:
        df['PM_TOT'] = df['single_premium']
    if 'Total_amount_payment' not in df.columns:
        df['Total_amount_payment'] = df['single_premium']

# ---- Now the original preprocessing steps, adjusted to be robust ----

# Remove rows with empty age values (guard if 'age' exists)
if 'age' in df.columns:
    # treat empty strings as NaN for this check
    df['age'] = df['age'].replace('', np.nan)
    df = df[df['age'].astype(bool)]
    # convert CSV age representations (commas) to floats if necessary
    df['age'] = df['age'].astype(str).str.replace(',', '.').astype(float)
else:
    raise KeyError("No 'age' column found after reading CSV. Check column names in your file.")

# Replace empty cells with 0 for certain numeric columns if any (keeps your logic)
df = df.replace('', 0)

# Convert optional numeric fields safely
for col in ['Partial Withdrawals', 'Scheduled Partial Redemption', 'Partial_Withdrawals', 'scheduled_partial_redemption']:
    if col in df.columns:
        df[col] = df[col].astype(str).str.replace(',', '.').astype(float)

# Ensure MARITAL_STATUS_AI exists as string if present in any form
if 'marital_status_ai' in df.columns and 'MARITAL_STATUS_AI' not in df.columns:
    df['MARITAL_STATUS_AI'] = df['marital_status_ai'].astype(str)

# If you have 'sex' mapped earlier to GENDER, ensure GENDER exists
if 'GENDER' not in df.columns and 'gender' in df.columns:
    df['GENDER'] = df['gender']

# Drop Policy_ID if present (use errors='ignore' style by checking)
if 'Policy_ID' in df.columns:
    df = df.drop(columns=['Policy_ID'])

# Define y safely (include only columns that actually exist)
y_cols = [c for c in ['Lapse Status', 'Partial Withdrawals', 'Scheduled Partial Redemption'] if c in df.columns]
if len(y_cols) == 0:
    # Try lowercase/lc variants
    if 'lapse_status' in df.columns:
        df['Lapse Status'] = df['lapse_status']
        y_cols = ['Lapse Status']
    else:
        raise KeyError("No lapse status column found. Expected 'Lapse Status' or 'lapse_status'.")

X = df.drop(columns=y_cols, errors='ignore')  # Use all other columns as features
y = df[y_cols]

# Split data into train and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# If y contains extra targets, drop the withdrawal columns from y_train/y_test if present
for c in ['Partial Withdrawals', 'Scheduled Partial Redemption']:
    if c in y_train.columns:
        y_train = y_train.drop(columns=[c], errors='ignore')
    if c in y_test.columns:
        y_test = y_test.drop(columns=[c], errors='ignore')

# Define numerical and categorical candidate lists, but only keep those present in X
candidate_numerical = ['Year', 'PM_TOT', 'age', 'Completed_Contract_Year', 'Total_amount_payment', 'EUR_Ratio']
numerical_features = [c for c in candidate_numerical if c in X_train.columns]

candidate_categorical = ['GENDER', 'DISTRIBUTION_CHANNEL', 'MARITAL_STATUS_AI', 'OCCUPATION_Class', 'Region_Classification']
categorical_features = [c for c in candidate_categorical if c in X_train.columns]

# Build ColumnTransformer dynamically based on available features
transformers = []
if numerical_features:
    transformers.append(('num', StandardScaler(), numerical_features))
if categorical_features:
    transformers.append(('cat', OneHotEncoder(drop='first'), categorical_features))

if len(transformers) == 0:
    raise RuntimeError("No numerical or categorical features found in X. Check your dataset and feature lists.")

preprocessor = ColumnTransformer(transformers=transformers)

# Preprocess the training and test data
X_train_preprocessed = preprocessor.fit_transform(X_train)
X_test_preprocessed = preprocessor.transform(X_test)

# Build feature names after transformation
numerical_feature_names = numerical_features.copy()
categorical_feature_names = []
if categorical_features:
    encoder = None
    # find the OneHotEncoder transformer in preprocessor
    for name, trans, cols in preprocessor.transformers_:
        if name == 'cat':
            encoder = trans
            cat_cols = cols
            break
    if encoder is not None:
        categorical_feature_names = encoder.get_feature_names_out(categorical_features).tolist()

all_feature_names = numerical_feature_names + categorical_feature_names
print("Transformed feature names:")
print(all_feature_names)

# -----------------------------
# PyTorch neural network section
# -----------------------------
# Convert data to PyTorch tensors
# y_train and y_test are DataFrames with single column 'Lapse Status'
y_train_array = y_train.values.ravel()
y_test_array = y_test.values.ravel()

X_train_tensor = torch.tensor(X_train_preprocessed.astype(np.float32))
y_train_tensor = torch.tensor(y_train_array.astype(np.float32))
X_test_tensor = torch.tensor(X_test_preprocessed.astype(np.float32))
y_test_tensor = torch.tensor(y_test_array, dtype=torch.long)

# Compute class weights to balance training (works for binary)
classes = np.unique(y_train_array)
class_weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train_array)
# ensure class_weights length >= 2 for indexing
if len(class_weights) == 1:
    class_weights = np.array([1.0, 1.0])
class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32)

# Create DataLoader
train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)

# Define neural network model
class SimpleNN(nn.Module):
    def __init__(self):
        super(SimpleNN, self).__init__()
        self.fc1 = nn.Linear(np.shape(X_train_preprocessed)[1], 64)
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, 1)  # Output is a single value (logit)
        self.dropout = nn.Dropout(0.3)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = self.dropout(x)
        x = torch.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)
        return x

model = SimpleNN()
# For BCEWithLogitsLoss, pos_weight expects a single value tensor for the positive class.
pos_weight_val = class_weights_tensor[1] if len(class_weights_tensor) > 1 else torch.tensor(1.0)
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_val)
optimizer = optim.Adam(model.parameters(), lr=0.001)

def accuracy_fn(y_true, y_pred):
    correct = torch.eq(y_true, y_pred).sum().item()
    acc = (correct / len(y_pred)) * 100
    return acc

def calculate_rmse(y_true, y_pred):
    return torch.sqrt(torch.mean((y_true - y_pred) ** 2))

# Train the model
num_epochs = 20
for epoch in range(num_epochs):
    epoch_loss = 0.0
    epoch_acc = 0.0
    for batch_X, batch_y in train_loader:
        outputs = model(batch_X).squeeze()
        # BCEWithLogitsLoss expects float targets
        batch_y_float = batch_y.float()
        loss = criterion(outputs, batch_y_float)
        preds = torch.round(torch.sigmoid(outputs))
        acc = accuracy_fn(y_true=batch_y, y_pred=preds)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()
        epoch_acc += acc / len(train_loader)
    print(f"Epoch {epoch+1}/{num_epochs}, Loss: {epoch_loss:.4f}, Acc: {epoch_acc:.2f}%")

# Evaluate the model
with torch.no_grad():
    y_test_logits = model(X_test_tensor).squeeze()
    y_train_logits = model(X_train_tensor).squeeze()
    y_test_probs = torch.sigmoid(y_test_logits)
    y_train_probs = torch.sigmoid(y_train_logits)

# compute best threshold by maximising f1-scores (guard empty thresholds)
try:
    precisions, recalls, thresholds = precision_recall_curve(y_test_array, y_test_probs.numpy())
    f1_scores = 2 * (precisions[:-1] * recalls[:-1]) / (precisions[:-1] + recalls[:-1] + 1e-10)
    if len(f1_scores) > 0:
        best_idx = np.argmax(f1_scores)
        best_threshold_ml = thresholds[best_idx]
    else:
        best_threshold_ml = 0.5
except Exception:
    best_threshold_ml = 0.5

y_test_pred_labels = (y_test_probs > best_threshold_ml).float()
accuracy_torch = accuracy_fn(y_true=y_test_tensor, y_pred=y_test_pred_labels)
print(f"PyTorch Model Accuracy (torch): {accuracy_torch:.4f}%")

rmse_train = calculate_rmse(y_train_tensor, y_train_probs).item()
rmse_test = calculate_rmse(y_test_tensor.float(), y_test_probs).item()
print(f"\n In-Sample (Train) RMSE: {rmse_train:.4f} \n Out-of-Sample (Test) RMSE: {rmse_test:.4f}")

# MAPE Score (NN)
y_test_np = y_test_tensor.numpy()
y_pred_np = y_test_pred_labels.numpy()
y_test_adj = np.where(y_test_np == 0, 1, y_test_np)
mape = np.mean(np.abs((y_test_np - y_pred_np) / y_test_adj)) * 100
print(f"Mean Absolute Percentage Error (MAPE) (NN): {mape:.2f}%")

# Feature Importance via gradients
def get_feature_importance(model, X_tensor):
    X_tensor = X_tensor.clone().detach().requires_grad_(True)
    preds = model(X_tensor).squeeze()
    loss = torch.mean(preds)
    loss.backward()
    importance = X_tensor.grad.abs().mean(dim=0).numpy()
    return importance

feature_importance = get_feature_importance(model, X_train_tensor)
feature_importance_df = pd.DataFrame({
    "Feature": all_feature_names,
    "Importance": feature_importance
}).sort_values(by="Importance", ascending=False)

print("\n🔍 Feature Importance (Higher = More Impact on Predictions):")
print(feature_importance_df)

# Confusion matrix for NN
threshold = best_threshold_ml
cm = confusion_matrix(y_test_array, (y_test_probs.numpy() > threshold).astype(int))
disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot(cmap=plt.cm.Blues)
plt.title(f'Confusion Matrix NN - Threshold {threshold * 100:.2f}%')
plt.show()

# -----------------------------
# Other models (GLM, LR, NB, DT, RF, XGB)
# -----------------------------
X_train_inter = X_train_preprocessed
X_test_inter = X_test_preprocessed

# GLM (statsmodels) - add intercept
glm_model = sm.GLM(y_train_array, sm.add_constant(X_train_inter), family=sm.families.Binomial()).fit()
predicted_lapse_prob_glm = glm_model.predict(sm.add_constant(X_test_inter))

# Logistic Regression (regular)
log_model = LogisticRegression(max_iter=1000)
log_model.fit(X_train_inter, y_train_array)
predicted_lapse_prob_log = log_model.predict_proba(X_test_inter)[:, 1]

# Lasso & Ridge
log_model_lasso = LogisticRegression(penalty='l1', solver='liblinear', max_iter=10000)
log_model_lasso.fit(X_train_inter, y_train_array)
predicted_lapse_prob_lasso = log_model_lasso.predict_proba(X_test_inter)[:, 1]

log_model_ridge = LogisticRegression(penalty='l2', solver='lbfgs', max_iter=10000)
log_model_ridge.fit(X_train_inter, y_train_array)
predicted_lapse_prob_ridge = log_model_ridge.predict_proba(X_test_inter)[:, 1]

# Naive Bayes
nb_model = GaussianNB()
nb_model.fit(X_train_inter, y_train_array)
predicted_lapse_prob_nb = nb_model.predict_proba(X_test_inter)[:, 1]

# Decision Tree
dt_model = DecisionTreeClassifier(random_state=42)
dt_model.fit(X_train_inter, y_train_array)
predicted_lapse_prob_dt = dt_model.predict_proba(X_test_inter)[:, 1]

# Random Forest
rf_model = RandomForestClassifier(random_state=42, n_estimators=100)
rf_model.fit(X_train_inter, y_train_array)
predicted_lapse_prob_rf = rf_model.predict_proba(X_test_inter)[:, 1]

# XGB with hyperparameter tuning (GridSearchCV)
neg, pos = np.bincount(y_train_array.astype(int))
scale_pos_weight = neg / pos if pos != 0 else 1.0
param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [3, 5, 7],
    'learning_rate': [0.01, 0.1],
    'subsample': [0.8, 1.0]
}
scorer = make_scorer(f1_score)
xgb_model = XGBClassifier(scale_pos_weight=scale_pos_weight, eval_metric="logloss", random_state=42, use_label_encoder=False)
grid = GridSearchCV(estimator=xgb_model, param_grid=param_grid, scoring=scorer, cv=3, verbose=1, n_jobs=-1)
grid.fit(X_train_inter, y_train_array)
best_model = grid.best_estimator_
print("Beste Parameter:", grid.best_params_)

predicted_lapse_prob_xgb = best_model.predict_proba(X_test_inter)[:, 1]

# compute best threshold for xgb
try:
    precisions, recalls, thresholds = precision_recall_curve(y_test_array, predicted_lapse_prob_xgb)
    f1_scores = 2 * (precisions[:-1] * recalls[:-1]) / (precisions[:-1] + recalls[:-1] + 1e-10)
    if len(f1_scores) > 0:
        best_idx = np.argmax(f1_scores)
        best_threshold_xgb = thresholds[best_idx]
    else:
        best_threshold_xgb = 0.5
except Exception:
    best_threshold_xgb = 0.5

# XGB feature importance (gain)
importance_xgb = best_model.get_booster().get_score(importance_type='gain')
df_importance = pd.DataFrame([
    {
        "feature": all_feature_names[int(fid[1:])] if fid.startswith('f') and int(fid[1:]) < len(all_feature_names) else fid,
        "importance": score
    }
    for fid, score in importance_xgb.items()
])
df_importance = df_importance.sort_values(by="importance", ascending=False).reset_index(drop=True)

importance_rf = rf_model.feature_importances_

# Prepare results DataFrames
results_xgb = pd.DataFrame({
    'y_true': y_test_array,
    'y_pred': (predicted_lapse_prob_xgb >= best_threshold_xgb).astype(int),
    'y_prob': predicted_lapse_prob_xgb
}, index=X_test.index)

results_rf = pd.DataFrame({
    'y_true': y_test_array,
    'y_pred': rf_model.predict(X_test_inter),
    'y_prob': predicted_lapse_prob_rf
}, index=X_test.index)

# Save results (paths may be adjusted)
results_xgb.to_csv("ergebnisse_xgb.csv", index=False)
results_rf.to_csv("ergebnisse_rf.csv", index=False)

# Merge X_test with results for analysis
df_merged_xgb = X_test.join(results_xgb)

false_positives = df_merged_xgb[(df_merged_xgb['y_true'] == 0) & (df_merged_xgb['y_pred'] == 1)]
true_negatives  = df_merged_xgb[(df_merged_xgb['y_true'] == 0) & (df_merged_xgb['y_pred'] == 0)]

for col in categorical_features:
    print(f"\nFeature: {col}")
    print("False Positives:")
    print(false_positives[col].value_counts(normalize=True))
    print("True Negatives:")
    print(true_negatives[col].value_counts(normalize=True))
    print("Alle Positiven:")
    if 'y_true' in df_merged_xgb.columns:
        print(df_merged_xgb[df_merged_xgb['y_true']==1][col].value_counts(normalize=True))

summary = []
for col in numerical_features:
    fn_mean = false_positives[col].mean() if col in false_positives.columns else np.nan
    fn_std = false_positives[col].std() if col in false_positives.columns else np.nan
    tp_mean = true_negatives[col].mean() if col in true_negatives.columns else np.nan
    tp_std = true_negatives[col].std() if col in true_negatives.columns else np.nan
    all_mean = df_merged_xgb[col].mean() if col in df_merged_xgb.columns else np.nan
    all_std = df_merged_xgb[col].std() if col in df_merged_xgb.columns else np.nan
    summary.append({
        'feature': col,
        'mean_false_positives': fn_mean,
        'std_false_positives': fn_std,
        'mean_true_negative': tp_mean,
        'std_true_negative': tp_std,
        'diff': (fn_mean - tp_mean) if (not np.isnan(fn_mean) and not np.isnan(tp_mean)) else np.nan,
        'mean_all': all_mean,
        'std_all': all_std
    })
df_summary = pd.DataFrame(summary).sort_values('diff', key=abs, ascending=False)
print(df_summary)

# Confusion matrix for XGB
threshold = best_threshold_xgb
cm = confusion_matrix(y_test_array, (predicted_lapse_prob_xgb >= threshold).astype(int))
disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot(cmap=plt.cm.Blues)
plt.title(f'Confusion Matrix XGB - Threshold {threshold * 100:.2f}%')
plt.show()

# Accuracy Calculation (use ravel() arrays)
y_test_ravel = y_test_array
acc_zeros = accuracy_score(y_test_ravel, np.zeros((len(y_test_ravel),), dtype=int))
acc_glm = accuracy_score(y_test_ravel, (predicted_lapse_prob_glm > threshold).astype(int))
acc_log = accuracy_score(y_test_ravel, (predicted_lapse_prob_log > threshold).astype(int))
acc_lasso = accuracy_score(y_test_ravel, (predicted_lapse_prob_lasso > threshold).astype(int))
acc_ridge = accuracy_score(y_test_ravel, (predicted_lapse_prob_ridge > threshold).astype(int))
acc_nb = accuracy_score(y_test_ravel, (predicted_lapse_prob_nb > threshold).astype(int))
acc_dt = accuracy_score(y_test_ravel, (predicted_lapse_prob_dt > threshold).astype(int))
acc_rf = accuracy_score(y_test_ravel, (predicted_lapse_prob_rf > threshold).astype(int))
acc_xgb = accuracy_score(y_test_ravel, (predicted_lapse_prob_xgb > threshold).astype(int))

print(f'Acc zeros baseline: {acc_zeros:.4f}')
print(f'Acc GLM: {acc_glm:.4f}, LR: {acc_log:.4f}, Lasso: {acc_lasso:.4f}, Ridge: {acc_ridge:.4f}')
print(f'Acc NB: {acc_nb:.4f}, DT: {acc_dt:.4f}, RF: {acc_rf:.4f}, XGB: {acc_xgb:.4f}')

# Compute MAPE for models (probabilities vs true labels: guarded)
def compute_mape_from_probs(y_true_arr, y_prob_arr):
    y_true_arr = np.array(y_true_arr).ravel()
    denom = np.where(y_true_arr == 0, 1, y_true_arr)
    return np.mean(np.abs((y_true_arr - y_prob_arr) / denom))

mape_glm = compute_mape_from_probs(y_test_ravel, predicted_lapse_prob_glm) if 'predicted_lapse_prob_glm' in locals() else np.nan
mape_log = compute_mape_from_probs(y_test_ravel, predicted_lapse_prob_log) if 'predicted_lapse_prob_log' in locals() else np.nan
mape_lasso = compute_mape_from_probs(y_test_ravel, predicted_lapse_prob_lasso) if 'predicted_lapse_prob_lasso' in locals() else np.nan
mape_ridge = compute_mape_from_probs(y_test_ravel, predicted_lapse_prob_ridge) if 'predicted_lapse_prob_ridge' in locals() else np.nan
mape_nb = compute_mape_from_probs(y_test_ravel, predicted_lapse_prob_nb) if 'predicted_lapse_prob_nb' in locals() else np.nan
mape_dt = compute_mape_from_probs(y_test_ravel, predicted_lapse_prob_dt) if 'predicted_lapse_prob_dt' in locals() else np.nan
mape_rf = compute_mape_from_probs(y_test_ravel, predicted_lapse_prob_rf) if 'predicted_lapse_prob_rf' in locals() else np.nan
mape_xgb = compute_mape_from_probs(y_test_ravel, predicted_lapse_prob_xgb) if 'predicted_lapse_prob_xgb' in locals() else np.nan

print(f'GLM MAPE: {mape_glm * 100:.2f}%')
print(f'Logistic Regression MAPE: {mape_log * 100:.2f}%')
print(f'Lasso Regression MAPE: {mape_lasso * 100:.2f}%')
print(f'Ridge Regression MAPE: {mape_ridge * 100:.2f}%')
print(f'Naive Bayes MAPE: {mape_nb * 100:.2f}%')
print(f'Decision Tree MAPE: {mape_dt * 100:.2f}%')
print(f'Random Forest MAPE: {mape_rf * 100:.2f}%')
print(f'XGB MAPE: {mape_xgb * 100:.2f}%')

# Output NN and XGB comparisons
results_xgb_nn = pd.DataFrame({
    'y_true': y_test_ravel,
    'y_prob_xgb': predicted_lapse_prob_xgb,
    'y_pred_xgb_best': (predicted_lapse_prob_xgb > best_threshold_xgb).astype(int),
    'y_pred_xgb_50': (predicted_lapse_prob_xgb > 0.5).astype(int),
    'y_prob_nn': y_test_probs.numpy(),
    'y_pred_nn_best': (y_test_probs.numpy() > best_threshold_ml).astype(int),
    'y_pred_nn_50': (y_test_probs.numpy() > 0.5).astype(int)
}, index=X_test.index)

df_merged_xgb_nn = X_test.join(results_xgb_nn)
df_merged_xgb_nn.to_csv("ergebnisse_xgb_nn.csv", index=False)

print("Script finished.")