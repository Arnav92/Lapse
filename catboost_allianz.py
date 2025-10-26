# 1. Setup and Library Imports
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from imblearn.over_sampling import ADASYN
from catboost import CatBoostClassifier
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

# Use a non-interactive backend for matplotlib to avoid potential display issues
import matplotlib as mpl
mpl.use('TkAgg')

# 2. Load and Prepare Data from Mock_Data.csv
# NOTE: Please replace 'Mock_Data.csv' with the actual file path if it's in a different directory.
file_path = 'Mock_Data.csv'
try:
    # Load the dataset, using the first column as the index
    df = pd.read_csv(file_path, index_col=0)
    print("Successfully loaded 'Mock_Data.csv'.")
except FileNotFoundError:
    print(f"Error: The file '{file_path}' was not found.")
    print("Please update the 'file_path' variable with the correct location of your CSV file.")
    # As a fallback for demonstration, create a small sample DataFrame
    # based on your provided snippet, so the script can still run.

    # --- FIXED FALLBACK DATA ---
    data = {
        'pol id': [0, 1, 1, 1, 1],
        'single premium': [16582.0, 2048.0, 2048.0, 2048.0, 2048.0],
        'sex': ['f', 'm', 'm', 'm', 'm'],
        'Occupation_class': ['OC_3', 'OC_3', 'OC_3', 'OC_3', 'OC_3'],
        'Distribution_channel': ['DC_1', 'DC_2', 'DC_2', 'DC_2', 'DC_2'],
        'time step': ['2009-01-01', '2007-01-01', '2008-01-01', '2009-01-01', '2010-01-01'],
        'age': [41, 53, 54, 55, 56],
        'completed contract years': [0.25, 0.75, 1.75, 2.75, 3.75],
        'CPIAUCSL': [-0.11, 2.08, 4.29, -0.11, 2.62],
        'TB3MS': [0.13, 4.98, 2.75, 0.13, 0.06],
        'GS10': [2.52, 4.76, 3.74, 2.52, 3.73],
        'kpi': [-0.226, -0.058, -0.356, 0.079, -0.467],
        'lapse probability': [9.713, 15.408, 21.299, 19.499, 15.6],
        'lapse status': [1, 0, 0, 0, 0]  # Creates 1 positive, 4 negative
    }
    df = pd.DataFrame(data)
    print("\n--- FALLBACK MODE ---")
    print("Using sample data because the CSV file was not found.")
    print("---------------------\n")

# --- Data Cleaning and Preparation ---
# Normalize column names (lowercase, underscore, strip spaces) for consistency
df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_')

# Rename columns to more descriptive names used in the modeling pipeline
rename_map = {
    'completed_contract_years': 'PolicyTenure',
    'age': 'Age',
    'single_premium': 'PremiumAmount',
    'distribution_channel': 'SalesChannel',
    'sex': 'Gender',
    'occupation_class': 'Occupation',
    'lapse_status': 'Lapse'
}
df.rename(columns=rename_map, inplace=True)

# Ensure 'Lapse' column is integer type
if 'Lapse' in df.columns:
    df['Lapse'] = df['Lapse'].astype(int)

# Drop columns that are not needed for this model version.
columns_to_drop = ['pol_id', 'time_step', 'cpiaucsl', 'tb3ms', 'gs10', 'kpi', 'lapse_probability']
df.drop(columns=columns_to_drop, inplace=True, errors='ignore')


# --- Feature Engineering Pipeline ---
# This function creates new features from the existing data
def engineer_features(df):
    df_eng = df.copy()

    # Create an interaction feature between Age and PremiumAmount
    if 'Age' in df_eng.columns and 'PremiumAmount' in df_eng.columns:
        df_eng['Age_x_Premium'] = df_eng['Age'] * df_eng['PremiumAmount']

    # --- FIXED FEATURE ENGINEERING ---
    # Handle potential division by zero if PolicyTenure can be 0
    if 'PremiumAmount' in df_eng.columns and 'PolicyTenure' in df_eng.columns:
        # Create a new feature 'PremiumPerTenure'
        # Added a small epsilon (1e-6) to avoid division by zero
        df_eng['PremiumPerTenure'] = df_eng['PremiumAmount'] / (df_eng['PolicyTenure'] + 1e-6)

    df_eng.replace([np.inf, -np.inf], 0, inplace=True)
    return df_eng


df_featured = engineer_features(df)
print("Original Class Distribution:")
print(df_featured['Lapse'].value_counts(normalize=True))

# 3. Data Preparation and Splitting
# Ensure 'Lapse' is not in features (X)
if 'Lapse' not in df_featured.columns:
    raise ValueError("Target variable 'Lapse' not found in DataFrame after cleaning/engineering.")

X = df_featured.drop('Lapse', axis=1)
y = df_featured['Lapse']

# Dynamically identify categorical and numerical feature names
numerical_features = X.select_dtypes(include=np.number).columns.tolist()
categorical_features = X.select_dtypes(include=['object', 'category']).columns.tolist()

print(f"\nNumerical features: {numerical_features}")
print(f"Categorical features: {categorical_features}\n")

# --- FIXED ColumnTransformer ---
# Create a preprocessing pipeline
# Numerical features will be scaled.
# Categorical features will be one-hot encoded. This is necessary for ADASYN.
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numerical_features),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_features)
    ],
    remainder='passthrough'  # Keep other columns if any
)

# CRITICAL STEP: Split data BEFORE resampling to prevent data leakage
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Apply the preprocessing pipeline
X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

# 4. Apply ADASYN to the Training Data Only
# ADASYN requires all data to be numeric, which our preprocessor handles.
print("\nApplying ADASYN to training data...")
# Check if there are enough samples in the minority class for ADASYN
n_minority = y_train.value_counts().min()
if n_minority > 5:  # ADASYN's default n_neighbors is 5
    adasyn = ADASYN(random_state=42, n_neighbors=min(n_minority - 1, 5))  # Ensure n_neighbors < minority samples
    X_train_resampled, y_train_resampled = adasyn.fit_resample(X_train_processed, y_train)
    print("\nNew Training Class Distribution after ADASYN:")
    print(pd.Series(y_train_resampled).value_counts(normalize=True))
elif n_minority > 0:
    print(f"\nSkipping ADASYN: Not enough minority samples ({n_minority}) for default n_neighbors=5.")
    X_train_resampled, y_train_resampled = X_train_processed, y_train
else:
    print(f"\nSkipping ADASYN: No minority samples found in training set.")
    X_train_resampled, y_train_resampled = X_train_processed, y_train

# 5. CatBoost Model Training
print("\nTraining CatBoost Classifier...")
# Since we one-hot encoded the features for ADASYN compatibility,
# we don't need to specify cat_features to CatBoost.
model = CatBoostClassifier(
    iterations=1000,
    verbose=200,
    random_seed=42,
    eval_metric='AUC',
    auto_class_weights='Balanced'  # Helps CatBoost handle imbalance internally as well
)

# Use an evaluation set to monitor for overfitting
eval_set = [(X_test_processed, y_test)]

model.fit(
    X_train_resampled, y_train_resampled,
    eval_set=eval_set,
    early_stopping_rounds=50  # Stop if performance on eval set doesn't improve
)

# 6. Prediction and Evaluation on the Untouched Test Set
print("\nEvaluating model on the test set...")
y_pred = model.predict(X_test_processed)
y_pred_proba = model.predict_proba(X_test_processed)[:, 1]

# --- Performance Metrics ---
print("\nClassification Report:")
# Set zero_division=0 to handle cases where a class has no predictions
print(classification_report(y_test, y_pred, zero_division=0))

# Check if both classes are present in y_test before calculating ROC AUC
if len(np.unique(y_test)) > 1:
    print(f"ROC AUC Score: {roc_auc_score(y_test, y_pred_proba):.4f}")
else:
    print("ROC AUC Score: Cannot be computed (only one class present in y_test).")

# --- Confusion Matrix Visualization ---
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Not Lapse', 'Lapse'],
            yticklabels=['Not Lapse', 'Lapse'])
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
# Save the plot to a file instead of showing it interactively
plt.savefig('confusion_matrix.png')
print("\nConfusion matrix plot saved to 'confusion_matrix.png'")

print("\nScript finished.")