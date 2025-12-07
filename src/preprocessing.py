import pandas as pd
import numpy as np
import os
import glob
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
import joblib

def preprocess_data():
    print("Starting data preprocessing...")
    
    # Locate raw data
    raw_files = glob.glob(os.path.join('data', 'raw', '*.csv'))
    if not raw_files:
        raise FileNotFoundError("No CSV files found in data/raw/")
    
    file_path = raw_files[0]
    print(f"Loading data from {file_path}")
    
    df = pd.read_csv(file_path)
    
    # Basic cleaning
    # The dataset often has '?' for missing values and some columns with extra tabs
    df.replace('?', np.nan, inplace=True)
    df.replace('\t?', np.nan, inplace=True)
    
    # Strip whitespace from column names and string values
    df.columns = df.columns.str.strip()
    for col in df.select_dtypes(include=['object']).columns:
        df[col] = df[col].str.strip()
    
    # Drop 'id' column if it exists
    if 'id' in df.columns:
        df.drop('id', axis=1, inplace=True)
        
    # Fix target column
    # Common target names: 'classification', 'class'
    target_col = 'classification'
    if target_col not in df.columns:
        # try to find it
        for col in df.columns:
            if 'class' in col.lower():
                target_col = col
                break
    
    print(f"Target column identified as: {target_col}")
    
    # Map target to 0/1
    # 'ckd' -> 1, 'notckd' -> 0
    # Handle variations like 'ckd\t'
    def map_target(x):
        x = x.lower().strip()
        if 'not' in x:
            return 0
        elif 'ckd' in x:
            return 1
        return np.nan

    print("Unique target values before mapping:", df[target_col].unique())
    df[target_col] = df[target_col].astype(str).apply(map_target)
    print("Unique target values after mapping:", df[target_col].unique())
    
    # Drop NaNs in target if any
    df.dropna(subset=[target_col], inplace=True)
    
    # Separate features and target
    X = df.drop(target_col, axis=1)
    y = df[target_col]
    
    # Handle specific numerical columns that might be read as objects due to '?'
    # List based on common CKD attributes
    num_cols = ['age', 'bp', 'bgr', 'bu', 'sc', 'sod', 'pot', 'hemo', 'pcv', 'wc', 'rc']
    for col in num_cols:
        if col in X.columns:
            X[col] = pd.to_numeric(X[col], errors='coerce')
            
    # Split numerical and categorical
    numerical_features = X.select_dtypes(include=['int64', 'float64']).columns
    categorical_features = X.select_dtypes(include=['object']).columns
    
    print(f"Numerical features: {list(numerical_features)}")
    print(f"Categorical features: {list(categorical_features)}")
    
    # Impute missing values
    # Numerical: Mean/Median
    num_imputer = SimpleImputer(strategy='median')
    X[numerical_features] = num_imputer.fit_transform(X[numerical_features])
    
    # Categorical: Mode
    cat_imputer = SimpleImputer(strategy='most_frequent')
    X[categorical_features] = cat_imputer.fit_transform(X[categorical_features])
    
    # Encode categorical
    label_encoders = {}
    for col in categorical_features:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col])
        label_encoders[col] = le
        
    # Scale numerical
    scaler = StandardScaler()
    X[numerical_features] = scaler.fit_transform(X[numerical_features])
    
    # Save processed data
    # Create DataFrame for saving
    X_df = pd.DataFrame(X, columns=X.columns)
    processed_df = pd.concat([X_df, y], axis=1)
    
    output_path = os.path.join('data', 'processed', 'ckd_processed.csv')
    processed_df.to_csv(output_path, index=False)
    print(f"Processed data saved to {output_path}")
    
    # Save artifacts (scalers, encoders, imputers) - Optional but good practice
    # For simplicity, we'll retrain/fit in the pipeline or save if needed for inference
    # Let's save them for inference
    os.makedirs('models', exist_ok=True)
    joblib.dump(scaler, 'models/scaler.pkl')
    joblib.dump(label_encoders, 'models/encoders.pkl')
    joblib.dump(num_imputer, 'models/num_imputer.pkl')
    joblib.dump(cat_imputer, 'models/cat_imputer.pkl')
    joblib.dump(numerical_features, 'models/numerical_features.pkl')
    joblib.dump(categorical_features, 'models/categorical_features.pkl')
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Save splits
    X_train.to_csv(os.path.join('data', 'processed', 'X_train.csv'), index=False)
    X_test.to_csv(os.path.join('data', 'processed', 'X_test.csv'), index=False)
    y_train.to_csv(os.path.join('data', 'processed', 'y_train.csv'), index=False)
    y_test.to_csv(os.path.join('data', 'processed', 'y_test.csv'), index=False)
    
    print("Preprocessing completed.")

if __name__ == "__main__":
    preprocess_data()
