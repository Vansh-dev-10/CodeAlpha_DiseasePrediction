"""
Disease Prediction using Machine Learning
-----------------------------------------
This script loads the Breast Cancer Wisconsin dataset, preprocesses the features,
trains Logistic Regression and Random Forest models, compares their performance,
saves the best model, and generates evaluation plots.

Internship Project for CodeAlpha.
"""

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

def setup_directories():
    """Ensure output directories exist."""
    os.makedirs('outputs', exist_ok=True)
    os.makedirs('saved_model', exist_ok=True)
    print("Created directory structure: 'outputs/' and 'saved_model/' if they did not exist.")

def load_and_preprocess_data():
    """
    Load Breast Cancer Wisconsin dataset, convert to DataFrame,
    check for missing values, scale features, and split into train/test sets.
    """
    print("\n--- 1. Loading & Preprocessing Data ---")
    data = load_breast_cancer()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = pd.Series(data.target, name='target')
    
    print(f"Dataset loaded: {X.shape[0]} samples, {X.shape[1]} features.")
    target_names = [str(name) for name in data.target_names]
    print(f"Target classes: {target_names} (0: Malignant, 1: Benign)")
    
    # Check for missing values
    missing_count = X.isnull().sum().sum()
    print(f"Total missing values in dataset: {missing_count}")
    
    # Split dataset (80% train, 20% test)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Data split: Train set size = {X_train.shape[0]}, Test set size = {X_test.shape[0]}")
    
    # Standardize features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Save the scaler alongside the model later to ensure preprocessing consistency
    joblib.dump(scaler, 'saved_model/scaler.pkl')
    print("StandardScaler fitted and saved to 'saved_model/scaler.pkl'.")
    
    return X_train_scaled, X_test_scaled, y_train, y_test, X.columns, target_names

def train_and_evaluate_models(X_train, X_test, y_train, y_test, target_names):
    """Train Logistic Regression and Random Forest models, and return evaluation results."""
    print("\n--- 2. Model Training & Evaluation ---")
    
    # Initialize models
    lr_model = LogisticRegression(max_iter=10000, random_state=42)
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    
    # Train Logistic Regression
    lr_model.fit(X_train, y_train)
    y_pred_lr = lr_model.predict(X_test)
    y_prob_lr = lr_model.predict_proba(X_test)[:, 1]
    
    # Train Random Forest
    rf_model.fit(X_train, y_train)
    y_pred_rf = rf_model.predict(X_test)
    y_prob_rf = rf_model.predict_proba(X_test)[:, 1]
    
    # Calculate metrics
    metrics = {}
    for name, y_pred, y_prob, model in [('Logistic Regression', y_pred_lr, y_prob_lr, lr_model),
                                       ('Random Forest', y_pred_rf, y_prob_rf, rf_model)]:
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        
        metrics[name] = {
            'accuracy': acc,
            'precision': prec,
            'recall': rec,
            'f1_score': f1,
            'predictions': y_pred,
            'probabilities': y_prob,
            'model': model
        }
        
        print(f"\n{name} Results:")
        print(f"Accuracy : {acc:.4f}")
        print(f"Precision: {prec:.4f}")
        print(f"Recall   : {rec:.4f}")
        print(f"F1 Score : {f1:.4f}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=target_names))
        
    return metrics

def plot_and_save_visualizations(metrics, y_test, feature_names, target_names, best_model_name):
    """Generate and save evaluation plots."""
    print("\n--- 4. Generating & Saving Visualizations ---")
    
    # 1. Accuracy Comparison Graph
    plt.figure(figsize=(8, 6))
    model_names = list(metrics.keys())
    accuracies = [metrics[m]['accuracy'] for m in model_names]
    
    # Visual aesthetics
    colors = ['#1f77b4', '#2ca02c']
    bars = plt.bar(model_names, accuracies, color=colors, width=0.5)
    plt.ylim(0, 1.1)
    plt.ylabel('Accuracy', fontsize=12)
    plt.title('Model Accuracy Comparison', fontsize=14, fontweight='bold', pad=15)
    
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2.0, height + 0.02, f'{height:.4%}', 
                 ha='center', va='bottom', fontsize=11, fontweight='bold')
                 
    plt.tight_layout()
    plt.savefig('outputs/accuracy_graph.png', dpi=300)
    plt.close()
    print("Saved 'outputs/accuracy_graph.png'")
    
    # 2. Confusion Matrix Heatmap for the Best Model
    best_pred = metrics[best_model_name]['predictions']
    cm = confusion_matrix(y_test, best_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
                xticklabels=target_names, yticklabels=target_names,
                annot_kws={"size": 14, "weight": "bold"})
    plt.xlabel('Predicted Label', fontsize=12, fontweight='bold')
    plt.ylabel('True Label', fontsize=12, fontweight='bold')
    plt.title(f'Confusion Matrix - {best_model_name} (Best Model)', fontsize=14, fontweight='bold', pad=15)
    plt.tight_layout()
    plt.savefig('outputs/confusion_matrix.png', dpi=300)
    plt.close()
    print("Saved 'outputs/confusion_matrix.png'")
    
    # 3. Feature Importance Graph (using Random Forest)
    # If RF model is trained, extract feature importances
    rf_model = metrics['Random Forest']['model']
    importances = rf_model.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    # Plot top 15 features
    top_n = 15
    plt.figure(figsize=(10, 8))
    sns.barplot(x=importances[indices[:top_n]], y=feature_names[indices[:top_n]], hue=feature_names[indices[:top_n]], palette='viridis', legend=False)
    plt.xlabel('Relative Feature Importance', fontsize=12)
    plt.title('Top 15 Most Informative Features (Random Forest)', fontsize=14, fontweight='bold', pad=15)
    plt.tight_layout()
    plt.savefig('outputs/feature_importance.png', dpi=300)
    plt.close()
    print("Saved 'outputs/feature_importance.png'")

def save_best_model(metrics):
    """Compare models by F1-Score (and Accuracy as tie-breaker) and save the best model."""
    print("\n--- 3. Selecting & Saving Best Model ---")
    
    lr_f1 = metrics['Logistic Regression']['f1_score']
    rf_f1 = metrics['Random Forest']['f1_score']
    
    if rf_f1 > lr_f1:
        best_name = 'Random Forest'
    elif lr_f1 > rf_f1:
        best_name = 'Logistic Regression'
    else:
        # Tie breaker: accuracy
        best_name = 'Logistic Regression' if metrics['Logistic Regression']['accuracy'] >= metrics['Random Forest']['accuracy'] else 'Random Forest'
        
    best_model = metrics[best_name]['model']
    joblib.dump(best_model, 'saved_model/disease_prediction_model.pkl')
    print(f"Selected Best Model: {best_name} (F1-score: {metrics[best_name]['f1_score']:.4f})")
    print("Saved best model to 'saved_model/disease_prediction_model.pkl'")
    
    return best_name

def run_prediction_demo(metrics, y_test, target_names, best_model_name):
    """Run prediction demonstration on a few sample data points."""
    print("\n--- 5. Prediction Demonstration (5 Samples) ---")
    
    best_predictions = metrics[best_model_name]['predictions']
    best_probs = metrics[best_model_name]['probabilities']
    
    # Select 5 samples from the test set
    y_test_array = np.array(y_test)
    
    print(f"Selected Model for Demo: {best_model_name}\n")
    print(f"{'Sample #':<10} | {'Actual Value':<15} | {'Predicted Value':<15} | {'Confidence':<10} | {'Status':<10}")
    print("-" * 65)
    
    # We display 5 samples
    demo_samples = 5
    for i in range(demo_samples):
        actual_class = target_names[y_test_array[i]]
        pred_class = target_names[best_predictions[i]]
        
        # Calculate confidence score
        # For class 1, probability is prob. For class 0, it's 1 - prob.
        confidence = best_probs[i] if best_predictions[i] == 1 else (1.0 - best_probs[i])
        
        status = "PASS" if best_predictions[i] == y_test_array[i] else "FAIL"
        
        print(f"Sample {i+1:<3} | {actual_class:<15} | {pred_class:<15} | {confidence:.2%} | {status:<10}")

def main():
    setup_directories()
    X_train, X_test, y_train, y_test, feature_names, target_names = load_and_preprocess_data()
    metrics = train_and_evaluate_models(X_train, X_test, y_train, y_test, target_names)
    best_model_name = save_best_model(metrics)
    plot_and_save_visualizations(metrics, y_test, feature_names, target_names, best_model_name)
    run_prediction_demo(metrics, y_test, target_names, best_model_name)
    print("\nProject pipeline execution completed successfully!")

if __name__ == '__main__':
    main()
