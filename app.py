import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import json
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc, accuracy_score, precision_score, recall_score, f1_score

st.set_page_config(page_title="CKD Prediction System", layout="wide")

# Paths
MODELS_DIR = 'models'
METRICS_PATH = os.path.join(MODELS_DIR, 'metrics.json')
DATA_PROCESSED_DIR = os.path.join('data', 'processed')

def load_artifacts():
    try:
        scaler = joblib.load(os.path.join(MODELS_DIR, 'scaler.pkl'))
        encoders = joblib.load(os.path.join(MODELS_DIR, 'encoders.pkl'))
        numerical_features = joblib.load(os.path.join(MODELS_DIR, 'numerical_features.pkl'))
        categorical_features = joblib.load(os.path.join(MODELS_DIR, 'categorical_features.pkl'))
        
        # Load feature columns order from X_train head
        X_train_head = pd.read_csv(os.path.join(DATA_PROCESSED_DIR, 'X_train.csv'), nrows=1)
        feature_columns = X_train_head.columns.tolist()
        
        return scaler, encoders, numerical_features, categorical_features, feature_columns
    except FileNotFoundError:
        st.error("Model artifacts not found. Please train the models first.")
        return None, None, None, None, None

def load_model(model_name):
    try:
        model = joblib.load(os.path.join(MODELS_DIR, f'{model_name}_model.pkl'))
        return model
    except FileNotFoundError:
        return None

def main():
    st.sidebar.title("Navigation")
    page = st.sidebar.radio("Go to", ["Prediction", "Model Metrics"])

    if page == "Prediction":
        show_prediction_page()
    elif page == "Model Metrics":
        show_metrics_page()

def show_predictions(model, X_test, y_test, model_name):
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader(f"{model_name} Confusion Matrix")
        cm = confusion_matrix(y_test, y_pred)
        fig, ax = plt.subplots()
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')
        st.pyplot(fig)
        plt.close(fig)

    with col2:
        if y_proba is not None:
            st.subheader(f"{model_name} ROC Curve")
            fpr, tpr, _ = roc_curve(y_test, y_proba)
            roc_auc = auc(fpr, tpr)
            
            fig, ax = plt.subplots()
            ax.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
            ax.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
            ax.set_xlim([0.0, 1.0])
            ax.set_ylim([0.0, 1.05])
            ax.set_xlabel('False Positive Rate')
            ax.set_ylabel('True Positive Rate')
            ax.legend(loc="lower right")
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.info(f"ROC Curve not available for {model_name} (no probability scores)")

def show_metrics_page():
    st.title("Model Performance Analysis")
    
    try:
        X_test = pd.read_csv(os.path.join(DATA_PROCESSED_DIR, 'X_test.csv'))
        y_test = pd.read_csv(os.path.join(DATA_PROCESSED_DIR, 'y_test.csv')).values.ravel()
    except FileNotFoundError:
        st.error("Test data not found. Please run the training pipeline first.")
        return

    model_names = ["LogisticRegression", "RandomForest", "SVM"]
    
    st.markdown("### Model Comparison Summary")
    
    metrics_data = []
    
    for name in model_names:
        model = load_model(name)
        if model:
            y_pred = model.predict(X_test)
            metrics_data.append({
                "Model": name,
                "Accuracy": accuracy_score(y_test, y_pred),
                "Precision": precision_score(y_test, y_pred),
                "Recall": recall_score(y_test, y_pred),
                "F1 Score": f1_score(y_test, y_pred)
            })
            
    if metrics_data:
        st.dataframe(pd.DataFrame(metrics_data).style.format({
            "Accuracy": "{:.2%}", "Precision": "{:.2%}", "Recall": "{:.2%}", "F1 Score": "{:.2%}"
        }))
    
    st.divider()
    
    st.markdown("### Detailed Visualization")
    selected_model_name = st.selectbox("Select Model for Detail", model_names)
    
    model = load_model(selected_model_name)
    if model:
        show_predictions(model, X_test, y_test, selected_model_name)
    else:
        st.warning(f"Model {selected_model_name} not found.")

def show_prediction_page():
    st.title("Chronic Kidney Disease Prediction")
    st.write("Enter patient data below to predict risk.")

    scaler, encoders, num_features, cat_features, feature_columns = load_artifacts()
    if scaler is None:
        return

    model_choice = st.selectbox("Choose Model", ["RandomForest", "LogisticRegression", "SVM"])
    model = load_model(model_choice)
    
    if model is None:
        st.error(f"Could not load {model_choice} model.")
        return

    input_data = {}
    
    col1, col2 = st.columns(2)
    
    # Label mapping for better UX
    labels = {
        'age': 'Age', 'bp': 'Blood Pressure', 'sg': 'Specific Gravity', 'al': 'Albumin', 'su': 'Sugar',
        'bgr': 'Blood Glucose Random', 'bu': 'Blood Urea', 'sc': 'Serum Creatinine', 'sod': 'Sodium',
        'pot': 'Potassium', 'hemo': 'Hemoglobin', 'pcv': 'Packed Cell Volume', 'wc': 'White Blood Cell Count',
        'rc': 'Red Blood Cell Count',
        'rbc': 'Red Blood Cells', 'pc': 'Pus Cell', 'pcc': 'Pus Cell Clumps', 'ba': 'Bacteria',
        'htn': 'Hypertension', 'dm': 'Diabetes Mellitus', 'cad': 'Coronary Artery Disease',
        'appet': 'Appetite', 'pe': 'Pedal Edema', 'ane': 'Anemia'
    }

    # Split features into 2 columns
    all_features = list(num_features) + list(cat_features)
    mid = len(all_features) // 2
    
    with col1:
        for feature in all_features[:mid]:
            label = labels.get(feature, feature)
            if feature in num_features:
                input_data[feature] = st.number_input(label, value=0.0, key=feature)
            elif feature in cat_features and feature in encoders:
                le = encoders[feature]
                options = list(le.classes_)
                input_data[feature] = st.selectbox(label, options, key=feature)

    with col2:
        for feature in all_features[mid:]:
            label = labels.get(feature, feature)
            if feature in num_features:
                input_data[feature] = st.number_input(label, value=0.0, key=feature)
            elif feature in cat_features and feature in encoders:
                le = encoders[feature]
                options = list(le.classes_)
                input_data[feature] = st.selectbox(label, options, key=feature)

    if st.button("Predict"):
        try:
            # 1. Create DataFrame
            input_df = pd.DataFrame([input_data])
            
            # 2. Encode Categorical
            for col in cat_features:
                if col in input_df.columns:
                    le = encoders[col]
                    input_df[col] = le.transform(input_df[col])
            
            # 3. Scale Numerical
            input_df[num_features] = scaler.transform(input_df[num_features])
            
            # 4. Reorder Columns
            input_df = input_df[feature_columns]
            
            # 5. Predict
            prediction = model.predict(input_df)[0]
            probability = model.predict_proba(input_df)[0][1] if hasattr(model, "predict_proba") else None
            
            st.divider()
            if prediction == 1:
                st.error(f"**High Risk** of Chronic Kidney Disease detected.")
                if probability is not None:
                    st.write(f"Confidence: {probability:.2%}")
            else:
                st.success(f"**Low Risk** (Healthy).")
                if probability is not None:
                    st.write(f"Confidence: {1 - probability:.2%}")
                
        except Exception as e:
            st.error(f"Prediction failed: {e}")
            st.write("Error details provided above. Please ensure input matches trained format.")

if __name__ == "__main__":
    main()
