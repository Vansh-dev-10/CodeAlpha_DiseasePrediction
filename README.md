# Disease Prediction using Machine Learning

[![Python Version](https://img.shields.io/badge/python-3.8%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-%23F7931E.svg?style=flat&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)

A complete, production-ready Machine Learning pipeline developed for the **CodeAlpha Machine Learning Internship**. This project focuses on binary classification to predict breast cancer tumors as Malignant or Benign using clinical data from the Breast Cancer Wisconsin dataset.

---

## 📌 Project Overview
This repository contains a modular Python pipeline that trains, compares, and evaluates machine learning classification algorithms: **Logistic Regression** and **Random Forest Classifier**. It standardizes features, executes hyperparameter-informed models, evaluates them using standard statistical metrics, saves the best-performing model, and generates graphical analytics plots.

---

## 🎯 Objective
- Load and preprocess the Breast Cancer Wisconsin dataset.
- Implement and compare a linear classifier (Logistic Regression) with an ensemble method (Random Forest).
- Measure performance using Accuracy, Precision, Recall, F1 Score, and Confusion Matrix.
- Select the best model and serialize it for downstream predictions.
- Provide a clean demonstration of real-time sample inference.

---

## 📊 Dataset Description
The model is trained on the **Breast Cancer Wisconsin (Diagnostic) Dataset** sourced directly from `sklearn.datasets`.
- **Total Samples:** 569
- **Features:** 30 numeric predictive attributes
- **Target Classes:** 2 (Malignant: 0, Benign: 1)
- **Data Balance:** 212 Malignant, 357 Benign

### Features Used:
The predictive features are computed from a digitized image of a fine needle aspirate (FNA) of a breast mass. They describe characteristics of the cell nuclei present in the image:
1. `radius` (mean of distances from center to points on the perimeter)
2. `texture` (standard deviation of gray-scale values)
3. `perimeter`
4. `area`
5. `smoothness` (local variation in radius lengths)
6. `compactness` ($perimeter^2 / area - 1.0$)
7. `concavity` (severity of concave portions of the contour)
8. `concave points` (number of concave portions of the contour)
9. `symmetry`
10. `fractal dimension` ("coastline approximation" - 1)

*For each image, the mean, standard error, and "worst" (largest) values of these features are calculated, resulting in 30 features.*

---

## ⚙️ Preprocessing Pipeline
1. **Data Load:** Conversion of Scikit-Learn bunch structure to `pandas.DataFrame`.
2. **Null-Value Scan:** Robust check verifying that there are zero missing values.
3. **Train-Test Split:** Stratified 80/20 split preserving target distribution.
4. **Standardization:** Fit `StandardScaler` on training set and transform both training and testing datasets.
5. **Serialization:** Save the fitted scaler to `saved_model/scaler.pkl` to scale future inputs identically.

---

## 🤖 Models Used
1. **Logistic Regression:**
   - Linear classifier configured with L2 regularization.
   - Max iterations set to 10,000 for convergence.
2. **Random Forest Classifier:**
   - Ensemble estimator with 100 decision trees.
   - Built-in feature importance ranking.

---

## 📈 Evaluation Results
The pipeline evaluates both models on the test set (114 samples) and automatically selects the best classifier based on F1-Score:

### Performance Summary:
| Metric | Logistic Regression (Selected) | Random Forest Classifier |
| :--- | :---: | :---: |
| **Accuracy** | **98.25%** | 95.61% |
| **Precision** | **98.61%** | 95.89% |
| **Recall** | **98.61%** | 97.22% |
| **F1 Score** | **98.61%** | 96.55% |

### Key Observations:
- **Logistic Regression** outperformed Random Forest on this dataset with an accuracy of **98.25%**.
- High recall (98.61%) indicates a very low rate of False Negatives, which is critical in clinical diagnostic applications to avoid missing malignant cases.

---

## 🖼️ Saved Visualizations
All plots are auto-generated and saved inside the `outputs/` folder:
- **`outputs/accuracy_graph.png`**: Bar chart comparing accuracy scores.
- **`outputs/confusion_matrix.png`**: Seaborn heatmap highlighting the True Positives, False Positives, True Negatives, and False Negatives of the best model.
- **`outputs/feature_importance.png`**: Plot of the top 15 features ranked by their Gini importance in the Random Forest model.

---

## 🚀 Execution Guide

### Prerequisites
- Python 3.8 or higher.
- `pip` package manager.

### 1. Installation
Clone the repository and install dependencies using:
```bash
pip install -r requirements.txt
```

### 2. Running the Pipeline
Execute the main python script to train the models, save the best classifier, generate visualization graphs, and display a prediction demo:
```bash
python disease_prediction.py
```

### Example Console Output:
```text
Created directory structure: 'outputs/' and 'saved_model/' if they did not exist.

--- 1. Loading & Preprocessing Data ---
Dataset loaded: 569 samples, 30 features.
Target classes: ['malignant', 'benign'] (0: Malignant, 1: Benign)
Total missing values in dataset: 0
Data split: Train set size = 455, Test set size = 114
StandardScaler fitted and saved to 'saved_model/scaler.pkl'.

--- 2. Model Training & Evaluation ---

Logistic Regression Results:
Accuracy : 0.9825
Precision: 0.9861
Recall   : 0.9861
F1 Score : 0.9861

Classification Report:
              precision    recall  f1-score   support

   malignant       0.98      0.98      0.98        42
      benign       0.99      0.99      0.99        72

    accuracy                           0.98       114
   macro avg       0.98      0.98      0.98       114
weighted avg       0.98      0.98      0.98       114


Random Forest Results:
Accuracy : 0.9561
Precision: 0.9589
Recall   : 0.9722
F1 Score : 0.9655

Classification Report:
              precision    recall  f1-score   support

   malignant       0.95      0.93      0.94        42
      benign       0.96      0.97      0.97        72

    accuracy                           0.96       114
   macro avg       0.96      0.95      0.95       114
weighted avg       0.96      0.96      0.96       114


--- 3. Selecting & Saving Best Model ---
Selected Best Model: Logistic Regression (F1-score: 0.9861)
Saved best model to 'saved_model/disease_prediction_model.pkl'

--- 4. Generating & Saving Visualizations ---
Saved 'outputs/accuracy_graph.png'
Saved 'outputs/confusion_matrix.png'
Saved 'outputs/feature_importance.png'

--- 5. Prediction Demonstration (5 Samples) ---
Selected Model for Demo: Logistic Regression

Sample #   | Actual Value    | Predicted Value | Confidence | Status    
-----------------------------------------------------------------
Sample 1   | malignant       | malignant       | 100.00%    | PASS      
Sample 2   | benign          | benign          | 100.00%    | PASS      
Sample 3   | malignant       | malignant       | 99.36%     | PASS      
Sample 4   | benign          | benign          | 53.35%     | PASS      
Sample 5   | malignant       | malignant       | 100.00%    | PASS      

Project pipeline execution completed successfully!
```

---

## 📂 Project Structure
```text
CodeAlpha_DiseasePrediction/
│
├── disease_prediction.py      # Core script (Modular ML Pipeline)
├── requirements.txt           # Python library dependencies
├── README.md                  # Project documentation
├── report_content.md          # Internship technical report
│
├── outputs/                   # Auto-generated plots
│   ├── accuracy_graph.png
│   ├── confusion_matrix.png
│   └── feature_importance.png
│
└── saved_model/               # Serialized model and scaler
    ├── disease_prediction_model.pkl
    └── scaler.pkl
```

---

## 🔮 Future Scope
- **Hyperparameter Tuning:** Implement GridSearchCV to optimize Random Forest and Logistic Regression hyperparameters.
- **Deep Learning:** Train a Multi-Layer Perceptron (MLP) or simple feedforward neural network.
- **Explainable AI (XAI):** Integrate SHAP (SHapley Additive exPlanations) to explain feature contributions for individual patients.
- **Cross-Validation:** Implement K-Fold cross-validation to assess model generalizability.
