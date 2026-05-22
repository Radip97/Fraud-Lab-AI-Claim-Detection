import os
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
from sklearn.utils.class_weight import compute_sample_weight
import warnings
warnings.filterwarnings('ignore')

def train_production_model():
    print("==================================================")
    print("  TRAINING OPTIMIZED FRAUD DETECTION MODEL (HGB)  ")
    print("==================================================")
    
    # Ensure models directory exists
    os.makedirs('models', exist_ok=True)
    
    # Load dataset
    csv_path = 'dataset/fraud_oracle.csv'
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset not found at {csv_path}!")
        
    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df)} records from {csv_path}")
    
    # Drop irrelevant columns
    drop_cols = ['PolicyNumber']
    df_clean = df.drop(columns=drop_cols)
    
    target_col = 'FraudFound_P'
    
    # 1. DIRTY DATA IMPUTATION & CLEANING (Age = 0 anomaly)
    holder_age_map = {
        '16 to 17': 16.5,
        '18 to 20': 19.0,
        '21 to 25': 23.0,
        '26 to 30': 28.0,
        '31 to 35': 33.0,
        '36 to 40': 38.0,
        '41 to 50': 45.5,
        '51 to 65': 58.0,
        'over 65': 70.0
    }
    
    def impute_age(row):
        if row['Age'] == 0:
            holder_cat = row['AgeOfPolicyHolder']
            return holder_age_map.get(holder_cat, 35.0)
        return row['Age']
        
    df_clean['Age'] = df_clean.apply(impute_age, axis=1)
    
    # 2. DOMAIN-SPECIFIC FEATURE ENGINEERING
    # Feature 1: Month Reporting Lag (Months delay)
    month_to_num = {
        'Jan': 1, 'Feb': 2, 'Mar': 3, 'Apr': 4, 'May': 5, 'Jun': 6,
        'Jul': 7, 'Aug': 8, 'Sep': 9, 'Oct': 10, 'Nov': 11, 'Dec': 12
    }
    
    def calculate_month_lag(row):
        try:
            acc_m = month_to_num.get(row['Month'], 1)
            clm_m = month_to_num.get(row['MonthClaimed'], 1)
            lag = clm_m - acc_m
            if lag < 0:
                lag += 12
            return lag
        except:
            return 0
            
    df_clean['MonthReportingLag'] = df_clean.apply(calculate_month_lag, axis=1)
    
    # Feature 2: High Fault Liability / No Police Report Interaction
    df_clean['FaultNoPoliceReport'] = ((df_clean['Fault'] == 'Policy Holder') & (df_clean['PoliceReportFiled'] == 'No')).astype(int)
    
    # Feature 3: Deductible Ratio to Estimated Vehicle Price
    price_map = {
        'more than 69000': 85000,
        '20000 to 29000': 24500,
        '30000 to 39000': 34500,
        'less than 20000': 15000,
        '40000 to 59000': 49500,
        '60000 to 69000': 64500
    }
    df_clean['EstVehicleValue'] = df_clean['VehiclePrice'].map(price_map).fillna(30000)
    df_clean['DeductibleRatio'] = df_clean['Deductible'] / df_clean['EstVehicleValue']
    
    # Redefine features
    features = [col for col in df_clean.columns if col != target_col]
    
    categorical_cols = df_clean[features].select_dtypes(include=['object']).columns.tolist()
    numerical_cols = df_clean[features].select_dtypes(exclude=['object']).columns.tolist()
    
    print(f"Number of categorical features: {len(categorical_cols)}")
    print(f"Number of numerical features: {len(numerical_cols)}")
    
    # 3. ENCODE CATEGORICAL DATA
    # Fit and save preprocessor category mapping dictionary for inference
    category_mappings = {}
    df_encoded = df_clean.copy()
    
    for col in categorical_cols:
        df_encoded[col] = df_encoded[col].astype(str).str.strip()
        unique_vals = sorted(df_encoded[col].unique().tolist())
        unique_vals.append('<unknown>')
        
        mapping = {val: idx for idx, val in enumerate(unique_vals)}
        category_mappings[col] = mapping
        df_encoded[col] = df_encoded[col].map(mapping)
        
    # Standardize numerical features (fill NaN with median)
    numerical_medians = {}
    for col in numerical_cols:
        median_val = df_encoded[col].median()
        numerical_medians[col] = median_val
        df_encoded[col] = df_encoded[col].fillna(median_val)
        
    X = df_encoded[features]
    y = df_encoded[target_col]
    
    # Categorical mask for HistGradientBoosting
    cat_mask = [col in categorical_cols for col in features]
    
    # Split train-test (80/20) stratified
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    
    # 4. TRAINING REGULARIZED HIST GRADIENT BOOSTING CLASSIFIER
    print("\nTraining Tuned HistGradientBoostingClassifier...")
    hgb_model = HistGradientBoostingClassifier(
        categorical_features=cat_mask,
        learning_rate=0.05,
        max_iter=120,
        max_depth=8,
        min_samples_leaf=30,
        l2_regularization=5.0,
        random_state=42
    )
    
    sample_weights = compute_sample_weight(class_weight='balanced', y=y_train)
    hgb_model.fit(X_train, y_train, sample_weight=sample_weights)
    
    # Evaluate model
    y_pred = hgb_model.predict(X_test)
    y_prob = hgb_model.predict_proba(X_test)[:, 1]
    
    print("\n--- Model Evaluation (Test Set) ---")
    print(classification_report(y_test, y_pred, target_names=['Clean', 'Fraud']))
    
    roc_auc = roc_auc_score(y_test, y_prob)
    print(f"ROC-AUC Score: {roc_auc:.4f}")
    
    cm = confusion_matrix(y_test, y_pred)
    print(f"Confusion Matrix:\n{cm}")
    
    # 5. COMPUTE PERMUTATION FEATURE IMPORTANCE
    print("\nComputing Permutation Feature Importances on Test Set...")
    r = permutation_importance(hgb_model, X_test, y_test, n_repeats=5, random_state=42)
    # Clip negative drops and normalize
    perm_importances = np.maximum(r.importances_mean, 0.0)
    if perm_importances.sum() > 0:
        perm_importances = perm_importances / perm_importances.sum()
        
    print("\n--- Top 10 Permutation-Based Important Features ---")
    importances_series = pd.Series(perm_importances, index=features).sort_values(ascending=False)
    for idx, (feature, imp) in enumerate(importances_series.head(10).items()):
        print(f"{idx+1}. {feature:<22} : {imp:.4f}")
        
    # Save the assets
    model_export_path = 'models/claim_fraud_model.pkl'
    preprocessor_export_path = 'models/claim_fraud_preprocessor.pkl'
    
    # Pack prep metadata including categorical mask and calculated feature importances
    preprocessor_data = {
        'categorical_cols': categorical_cols,
        'numerical_cols': numerical_cols,
        'features': features,
        'category_mappings': category_mappings,
        'numerical_medians': numerical_medians,
        'cat_mask': cat_mask,
        'feature_importances': perm_importances.tolist()
    }
    
    joblib.dump(hgb_model, model_export_path)
    joblib.dump(preprocessor_data, preprocessor_export_path)
    
    print(f"\n[SUCCESS] Saved trained HistGradientBoosting model to: {model_export_path}")
    print(f"[SUCCESS] Saved preprocessor configuration to: {preprocessor_export_path}")
    print("==================================================")

if __name__ == '__main__':
    train_production_model()
