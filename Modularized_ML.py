# modular_ml_pipeline.py
# -*- coding: utf-8 -*-
"""
Modular ML pipeline based on the user's original script.
Author: adapted for Arnav
"""

import warnings
warnings.filterwarnings("ignore")

import os
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('TkAgg')   # keep your backend setting
import matplotlib.pyplot as plt

import statsmodels.api as sm

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    precision_recall_curve,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    accuracy_score,
    make_scorer
)
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.class_weight import compute_class_weight

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

from xgboost import XGBClassifier

# ---------------------------
# Configuration / constants
# ---------------------------
FILE_PATH = 'D:/TUM/Semesters/Semester 5/Project Study (Allianz)/Pre-contract/Mock_Data.csv'
RANDOM_STATE = 42
TEST_SIZE = 0.2
BATCH_SIZE = 64
NUM_EPOCHS = 20
NN_LEARNING_RATE = 1e-3

# ---------------------------
# Helpers: IO / Data loading
# ---------------------------
def load_csv_best_effort(file_path: str, index_col=0, sep=',', decimal='.'):
    """
    Read csv robustly; convert column names to normalized form.
    Returns: DataFrame
    """
    df = pd.read_csv(file_path, sep=sep, decimal=decimal, index_col=index_col, keep_default_na=False)
    # normalize columns to lowercase underscored
    df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_')
    return df

# ---------------------------
# Helpers: Column mapping & light cleaning
# ---------------------------
def map_expected_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create or rename columns to expected names used in downstream pipeline.
    This is intentionally permissive / best-effort.
    """
    col_map = {
        'pol_id': 'Policy_ID',
        'pol id': 'Policy_ID',
        'polid': 'Policy_ID',
        'sex': 'GENDER',
        'gender': 'GENDER',
        'distribution_channel': 'DISTRIBUTION_CHANNEL',
        'occupation_class': 'OCCUPATION_Class',
        'occupation_class': 'OCCUPATION_Class',
        'completed_contract_years': 'Completed_Contract_Year',
        'completed_contract_year': 'Completed_Contract_Year',
        'time_step': 'time_step',
        'time step': 'time_step',
        'single_premium': 'PM_TOT',
        'single_premium_amount': 'PM_TOT',
        'total_amount_payment': 'Total_amount_payment',
        'eur_ratio': 'EUR_Ratio',
        'lapse_status': 'Lapse Status',
        'lapse status': 'Lapse Status',
        'lapse_probability': 'lapse probability',
        'lapse probability': 'lapse probability',
        'age': 'age'
    }
    # For each known lower-case column, copy to expected name if exists
    for lower_name, expected_name in col_map.items():
        if lower_name in df.columns and expected_name not in df.columns:
            df[expected_name] = df[lower_name]
    return df

# ---------------------------
# Preprocessing & feature extraction
# ---------------------------
def prepare_target_and_features(df: pd.DataFrame):
    """
    Do the dataset-specific cleaning you had: remove empty ages, numeric conversions,
    define X and y, and split.
    Returns: X_train, X_test, y_train, y_test, df (cleaned)
    """
    # Age handling
    if 'age' not in df.columns:
        raise KeyError("No 'age' column found after reading CSV. Check column names in your file.")
    df['age'] = df['age'].replace('', np.nan)
    df = df[df['age'].astype(bool)]
    df['age'] = df['age'].astype(str).str.replace(',', '.').astype(float)

    # Replace empty strings with 0 in whole frame (keeps your original logic)
    df = df.replace('', 0)

    # Optional numeric conversions - keep safe
    for col in ['partial_withdrawals', 'partial_withdrawal', 'scheduled_partial_redemption', 'scheduled_partial_redemption']:
        if col in df.columns:
            df[col] = df[col].astype(str).str.replace(',', '.').astype(float)

    # Map marital / gender if present
    if 'marital_status_ai' in df.columns and 'MARITAL_STATUS_AI' not in df.columns:
        df['MARITAL_STATUS_AI'] = df['marital_status_ai'].astype(str)
    if 'gender' in df.columns and 'GENDER' not in df.columns:
        df['GENDER'] = df['gender']

    # Drop Policy_ID if present
    if 'Policy_ID' in df.columns:
        df = df.drop(columns=['Policy_ID'])

    # Determine y columns (prioritize 'lapse_status' variants)
    y_candidates = [c for c in ['Lapse Status', 'lapse_status', 'lapse status'] if c in df.columns]
    if not y_candidates:
        raise KeyError("No lapse status column found. Expected 'Lapse Status' or 'lapse_status'.")
    # Normalize to 'Lapse Status' (single column)
    if 'Lapse Status' not in df.columns:
        df['Lapse Status'] = df[y_candidates[0]]

    # Build X and y
    # Keep the original intention: keep 'lapse probability' if present for later comparison
    target_cols = ['Lapse Status', 'Partial Withdrawals', 'Scheduled Partial Redemption']
    target_cols_present = [c for c in target_cols if c in df.columns]
    X = df.drop(columns=target_cols_present, errors='ignore')
    y = df[['Lapse Status']]  # keep as DataFrame for consistent indexing

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)

    return X_train, X_test, y_train, y_test, df

def build_preprocessor(X_train: pd.DataFrame, numerical_candidates=None, categorical_candidates=None):
    """
    Build a ColumnTransformer based on available candidates.
    Returns: preprocessor, numerical_features, categorical_features
    """
    if numerical_candidates is None:
        numerical_candidates = ['Year', 'PM_TOT', 'age', 'Completed_Contract_Year', 'Total_amount_payment', 'EUR_Ratio']
    if categorical_candidates is None:
        categorical_candidates = ['GENDER', 'DISTRIBUTION_CHANNEL', 'MARITAL_STATUS_AI', 'OCCUPATION_Class', 'Region_Classification']

    numerical_features = [c for c in numerical_candidates if c in X_train.columns]
    categorical_features = [c for c in categorical_candidates if c in X_train.columns]

    transformers = []
    if numerical_features:
        transformers.append(('num', StandardScaler(), numerical_features))
    if categorical_features:
        transformers.append(('cat', OneHotEncoder(drop='first'), categorical_features))

    if len(transformers) == 0:
        raise RuntimeError("No numerical or categorical features found. Check your dataset and feature lists.")

    preprocessor = ColumnTransformer(transformers=transformers)
    return preprocessor, numerical_features, categorical_features

def get_feature_names_from_preprocessor(preprocessor: ColumnTransformer, numerical_features, categorical_features):
    """
    Reconstruct all feature names after ColumnTransformer applied.
    """
    cat_names = []
    if categorical_features:
        # locate encoder
        for name, trans, cols in preprocessor.transformers_:
            if name == 'cat':
                encoder = trans
                break
        else:
            encoder = None
        if encoder is not None:
            cat_names = encoder.get_feature_names_out(categorical_features).tolist()
    return numerical_features + cat_names

# ---------------------------
# PyTorch NN (wrapped)
# ---------------------------
class SimpleNN(nn.Module):
    def __init__(self, input_dim: int, hidden1=64, hidden2=32, dropout=0.3):
        super(SimpleNN, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden1)
        self.fc2 = nn.Linear(hidden1, hidden2)
        self.fc3 = nn.Linear(hidden2, 1)  # logit
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = self.dropout(x)
        x = torch.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)
        return x

def prepare_torch_data(X_train_np, X_test_np, y_train_arr, y_test_arr):
    X_train_tensor = torch.tensor(X_train_np.astype(np.float32))
    X_test_tensor = torch.tensor(X_test_np.astype(np.float32))
    y_train_tensor = torch.tensor(y_train_arr.astype(np.float32))
    # keep classification labels as long for some metrics, floats for loss
    y_test_tensor_long = torch.tensor(y_test_arr.astype(np.int64), dtype=torch.long)
    return X_train_tensor, X_test_tensor, y_train_tensor, y_test_tensor_long

def train_nn(model, criterion, optimizer, train_loader, num_epochs=NUM_EPOCHS):
    model.train()
    for epoch in range(num_epochs):
        epoch_loss = 0.0
        epoch_acc = 0.0
        for batch_X, batch_y in train_loader:
            outputs = model(batch_X).squeeze()
            loss = criterion(outputs, batch_y.float())
            preds = torch.round(torch.sigmoid(outputs))
            acc = (preds == batch_y).float().mean().item() * 100
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            epoch_acc += acc / len(train_loader)
        print(f"[NN] Epoch {epoch+1}/{num_epochs} -- Loss: {epoch_loss:.4f} Acc: {epoch_acc:.2f}%")
    return model

def evaluate_nn(model, X_test_tensor, y_test_arr):
    model.eval()
    with torch.no_grad():
        logits = model(X_test_tensor).squeeze()
        probs = torch.sigmoid(logits).numpy()
    # pick best threshold from precision-recall on test set
    try:
        precisions, recalls, thresholds = precision_recall_curve(y_test_arr, probs)
        f1s = 2 * (precisions[:-1] * recalls[:-1]) / (precisions[:-1] + recalls[:-1] + 1e-10)
        best_threshold = thresholds[np.argmax(f1s)] if len(f1s) > 0 else 0.5
    except Exception:
        best_threshold = 0.5
    preds = (probs > best_threshold).astype(int)
    return probs, preds, best_threshold

# ---------------------------
# Classic sklearn model training / helper
# ---------------------------
def train_and_predict_sklearn(model, X_train, y_train, X_test):
    """Fit sklearn-like model and return predicted probabilities for class 1."""
    model.fit(X_train, y_train)
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X_test)[:, 1]
    else:
        # fallback to decision function then sigmoided
        scores = model.decision_function(X_test)
        probs = 1 / (1 + np.exp(-scores))
    return probs

# ---------------------------
# XGBoost tuning wrapper
# ---------------------------
def xgb_grid_search(X_train, y_train, param_grid=None, cv=3, scorer=None):
    if param_grid is None:
        param_grid = {
            'n_estimators': [100, 200],
            'max_depth': [3, 5],
            'learning_rate': [0.01, 0.1],
            'subsample': [0.8, 1.0]
        }
    if scorer is None:
        scorer = make_scorer(f1_score)
    # compute scale_pos_weight
    neg, pos = np.bincount(y_train.astype(int))
    scale_pos_weight = (neg / pos) if pos != 0 else 1.0
    xgb = XGBClassifier(scale_pos_weight=scale_pos_weight, eval_metric="logloss", random_state=RANDOM_STATE, use_label_encoder=False)
    grid = GridSearchCV(xgb, param_grid=param_grid, scoring=scorer, cv=cv, n_jobs=-1, verbose=1)
    grid.fit(X_train, y_train)
    return grid.best_estimator_, grid.best_params_

# ---------------------------
# Metrics / evaluation utilities
# ---------------------------
def get_best_threshold_by_f1(y_true, y_probs):
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_probs)
    f1s = 2 * (precisions[:-1] * recalls[:-1]) / (precisions[:-1] + recalls[:-1] + 1e-10)
    if len(f1s) == 0:
        return 0.5
    return thresholds[np.argmax(f1s)]

def confusion_plot(y_true, y_pred, title="Confusion Matrix"):
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(cmap=plt.cm.Blues)
    plt.title(title)
    plt.show()

def compute_mape_from_probs(y_true_arr, y_prob_arr):
    y_true_arr = np.array(y_true_arr).ravel()
    denom = np.where(y_true_arr == 0, 1, y_true_arr)
    return np.mean(np.abs((y_true_arr - y_prob_arr) / denom))

# ---------------------------
# Main pipeline orchestration
# ---------------------------
def main(file_path=FILE_PATH):
    # 1) Load
    df = load_csv_best_effort(file_path)
    df = map_expected_columns(df)

    # 2) Prepare X, y and split
    X_train, X_test, y_train_df, y_test_df, df_cleaned = prepare_target_and_features(df)
    y_train = y_train_df.values.ravel().astype(int)
    y_test = y_test_df.values.ravel().astype(int)

    # 3) Preprocessor
    preprocessor, num_feats, cat_feats = build_preprocessor(X_train)
    X_train_prep = preprocessor.fit_transform(X_train)
    X_test_prep = preprocessor.transform(X_test)

    # 4) Feature names
    feature_names = get_feature_names_from_preprocessor(preprocessor, num_feats, cat_feats)
    print("Transformed feature names:", feature_names)

    # ---------------- NN section ----------------
    # Prepare tensors
    X_train_tensor, X_test_tensor, y_train_tensor_float, y_test_tensor_long = prepare_torch_data(X_train_prep, X_test_prep, y_train, y_test)

    # compute class weights
    classes = np.unique(y_train)
    class_weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    if len(class_weights) == 1:
        class_weights = np.array([1.0, 1.0])
    class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32)
    pos_weight_val = class_weights_tensor[1] if len(class_weights_tensor) > 1 else torch.tensor(1.0)

    nn_model = SimpleNN(input_dim=X_train_prep.shape[1])
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_val)
    optimizer = optim.Adam(nn_model.parameters(), lr=NN_LEARNING_RATE)

    train_dataset = TensorDataset(X_train_tensor, y_train_tensor_float)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

    print("\n--- Training Neural Network ---")
    nn_model = train_nn(nn_model, criterion, optimizer, train_loader, num_epochs=NUM_EPOCHS)

    print("\n--- Evaluating Neural Network ---")
    nn_probs, nn_preds, nn_best_threshold = evaluate_nn(nn_model, X_test_tensor, y_test)
    print(f"NN best threshold (by F1): {nn_best_threshold:.4f}")
    confusion_plot(y_test, nn_preds, title=f"NN Confusion Matrix (thr={nn_best_threshold:.3f})")

    # ---------------- sklearn & xgb section ----------------
    print("\n--- Training Classical Models ---")
    # GLM (statsmodels)
    glm_model = sm.GLM(y_train, sm.add_constant(X_train_prep), family=sm.families.Binomial()).fit()
    probs_glm = glm_model.predict(sm.add_constant(X_test_prep))

    # Logistic Regression (regular)
    log_model = LogisticRegression(max_iter=1000)
    probs_log = train_and_predict_sklearn(log_model, X_train_prep, y_train, X_test_prep)

    # Lasso & Ridge
    log_lasso = LogisticRegression(penalty='l1', solver='liblinear', max_iter=10000)
    probs_lasso = train_and_predict_sklearn(log_lasso, X_train_prep, y_train, X_test_prep)

    log_ridge = LogisticRegression(penalty='l2', solver='lbfgs', max_iter=10000)
    probs_ridge = train_and_predict_sklearn(log_ridge, X_train_prep, y_train, X_test_prep)

    # Naive Bayes / Decision Tree / RandomForest
    nb_model = GaussianNB(); probs_nb = train_and_predict_sklearn(nb_model, X_train_prep, y_train, X_test_prep)
    dt_model = DecisionTreeClassifier(random_state=RANDOM_STATE); probs_dt = train_and_predict_sklearn(dt_model, X_train_prep, y_train, X_test_prep)
    rf_model = RandomForestClassifier(random_state=RANDOM_STATE, n_estimators=100); probs_rf = train_and_predict_sklearn(rf_model, X_train_prep, y_train, X_test_prep)

    # XGB Grid Search
    xgb_best, best_params = xgb_grid_search(X_train_prep, y_train)
    print("XGB best params:", best_params)
    probs_xgb = xgb_best.predict_proba(X_test_prep)[:, 1]

    # Choose thresholds for classical models by F1
    thr_xgb = get_best_threshold_by_f1(y_test, probs_xgb)
    thr_glm = get_best_threshold_by_f1(y_test, probs_glm)
    thr_log = get_best_threshold_by_f1(y_test, probs_log)

    print("\n--- Confusion Matrices (examples) ---")
    confusion_plot(y_test, (probs_xgb >= thr_xgb).astype(int), title=f"XGB Confusion Matrix (thr={thr_xgb:.3f})")
    confusion_plot(y_test, (probs_log >= thr_log).astype(int), title=f"LogReg Confusion Matrix (thr={thr_log:.3f})")

    # Accuracy summary
    def acc_from_probs(probs, thr):
        return accuracy_score(y_test, (probs >= thr).astype(int))

    accs = {
        'GLM': acc_from_probs(probs_glm, thr_glm),
        'LogReg': acc_from_probs(probs_log, thr_log),
        'Lasso': acc_from_probs(probs_lasso, thr_log),
        'Ridge': acc_from_probs(probs_ridge, thr_log),
        'NaiveBayes': acc_from_probs(probs_nb, get_best_threshold_by_f1(y_test, probs_nb)),
        'DT': acc_from_probs(probs_dt, get_best_threshold_by_f1(y_test, probs_dt)),
        'RF': acc_from_probs(probs_rf, get_best_threshold_by_f1(y_test, probs_rf)),
        'XGB': acc_from_probs(probs_xgb, thr_xgb),
        'NN': accuracy_score(y_test, nn_preds)
    }
    print("Accuracy summary (example):")
    for k, v in accs.items():
        print(f"{k}: {v:.4f}")

    # Compute & print MAPE-like measure for each model (probabilities vs true)
    mape_results = {
        'GLM': compute_mape_from_probs(y_test, probs_glm),
        'LogReg': compute_mape_from_probs(y_test, probs_log),
        'Lasso': compute_mape_from_probs(y_test, probs_lasso),
        'Ridge': compute_mape_from_probs(y_test, probs_ridge),
        'NB': compute_mape_from_probs(y_test, probs_nb),
        'DT': compute_mape_from_probs(y_test, probs_dt),
        'RF': compute_mape_from_probs(y_test, probs_rf),
        'XGB': compute_mape_from_probs(y_test, probs_xgb),
        'NN': compute_mape_from_probs(y_test, nn_probs)
    }
    print("\nMAPE-like (probabilities vs labels) %:")
    for k, v in mape_results.items():
        print(f"{k}: {v * 100:.2f}%")

    # Save resultsframes example (XGB & NN)
    results_xgb_nn = pd.DataFrame({
        'y_true': y_test,
        'y_prob_xgb': probs_xgb,
        'y_pred_xgb_best': (probs_xgb > thr_xgb).astype(int),
        'y_prob_nn': nn_probs,
        'y_pred_nn_best': nn_preds
    }, index=X_test.index)

    results_xgb_nn.to_csv("ergebnisse_xgb_nn.csv", index=False)
    print("\nSaved results to ergebnisse_xgb_nn.csv")

if __name__ == "__main__":
    main(FILE_PATH)