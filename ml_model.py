import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import joblib
import os

def train_model():
    """Train and evaluate a Random Forest model."""
    df = pd.read_csv('data/processed_launches.csv')
    
    # Features and target
    X = df.drop(['success', 'date', 'flight_number'], axis=1)
    y = df['success']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train model
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # Evaluate model
    y_pred = model.predict(X_test)
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1': f1_score(y_test, y_pred)
    }
    
    # Cross-validation
    cv_scores = cross_val_score(model, X, y, cv=5, scoring='accuracy')
    metrics['cv_accuracy'] = np.mean(cv_scores)
    
    # Save model
    if not os.path.exists('models'):
        os.makedirs('models')
    joblib.dump(model, 'models/rf_model.pkl')
    
    return model, metrics, X.columns.tolist()

def predict_launch(params, model, feature_columns):
    """Predict launch success for given parameters."""
    input_df = pd.DataFrame([params])
    input_df = input_df.reindex(columns=feature_columns, fill_value=0)
    prob = model.predict_proba(input_df)[0][1]
    return prob

if __name__ == "__main__":
    model, metrics, feature_columns = train_model()
    print("Model Metrics:", metrics)
    print("Model saved to models/rf_model.pkl")