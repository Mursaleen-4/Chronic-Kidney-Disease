import pandas as pd
import numpy as np
import os
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

def train_models():
    print("Starting model training...")
    
    # Load data
    try:
        X_train = pd.read_csv(os.path.join('data', 'processed', 'X_train.csv'))
        y_train = pd.read_csv(os.path.join('data', 'processed', 'y_train.csv')).values.ravel()
        X_test = pd.read_csv(os.path.join('data', 'processed', 'X_test.csv'))
        y_test = pd.read_csv(os.path.join('data', 'processed', 'y_test.csv')).values.ravel()
    except FileNotFoundError:
        print("Processed data not found. Please run preprocessing first.")
        return

    # Initialize models and param grids
    models = {
        'LogisticRegression': {
            'model': LogisticRegression(),
            'params': {
                'C': [0.1, 1, 10],
                'solver': ['liblinear']
            }
        },
        'RandomForest': {
            'model': RandomForestClassifier(),
            'params': {
                'n_estimators': [10, 50, 100],
                'max_depth': [None, 10, 20],
                'random_state': [42]
            }
        },
        'SVM': {
            'model': SVC(probability=True),
            'params': {
                'C': [0.1, 1, 10],
                'kernel': ['linear', 'rbf', 'poly']
            }
        }
    }
    
    results = {}
    
    for name, mp in models.items():
        print(f"Training {name}...")
        clf = GridSearchCV(mp['model'], mp['params'], cv=5, return_train_score=False, n_jobs=-1)
        clf.fit(X_train, y_train)
        
        print(f"Best params for {name}: {clf.best_params_}")
        print(f"Best score for {name}: {clf.best_score_}")
        
        # Evaluate on test set
        y_pred = clf.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        print(f"Test Accuracy for {name}: {acc}")
        
        # Save model
        model_path = os.path.join('models', f'{name}_model.pkl')
        joblib.dump(clf.best_estimator_, model_path)
        
        results[name] = {
            'best_params': clf.best_params_,
            'test_accuracy': acc,
            'model_path': model_path
        }

    # Save metrics to JSON
    import json
    metrics_path = os.path.join('models', 'metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump(results, f, indent=4)
    print(f"Metrics saved to {metrics_path}")
        
    print("Training completed.")
    return results

if __name__ == "__main__":
    train_models()
