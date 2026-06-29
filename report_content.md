# INTERNSHIP TECHNICAL REPORT
## PROJECT: Disease Prediction using Machine Learning

---

### 1. Abstract
The rapid growth of diagnostic imaging and clinical data has opened new horizons for automated medical diagnostic tools. This report presents a machine learning framework developed during the CodeAlpha Internship to predict breast cancer tumor malignancy. Using the Breast Cancer Wisconsin dataset, we built a diagnostic pipeline comparing Logistic Regression and Random Forest models. The results indicate that Logistic Regression, combined with feature standardization, achieves a high classification accuracy of 98.25% and an F1 Score of 98.61% on the test set. By selecting the top-performing model, this project establishes a reliable, non-invasive computational approach for oncology screening.

---

### 2. Introduction
Early diagnosis of breast cancer is critical for improving patient survival rates and establishing effective clinical intervention plans. Clinicians typically analyze digitized images of fine needle aspirates (FNA) to classify masses. However, manual diagnosis requires significant expertise and is susceptible to human subjectivity and fatigue. Modern machine learning techniques can analyze high-dimensional clinical features to aid medical professionals. This project develops a reproducible, robust machine learning pipeline to automate tumor prediction using Scikit-Learn.

---

### 3. Problem Statement
The primary challenge in clinical breast cancer diagnosis is distinguishing malignant (cancerous) from benign (non-cancerous) tumors based on geometric characteristics of cell nuclei. False negatives (missing a malignant tumor) carry high risk, while false positives cause unnecessary psychological stress and medical procedures. Developing a model that maximizes classification accuracy while minimizing false negatives is critical.

---

### 4. Objective
- Implement a complete machine learning model lifecycle (data loading, preprocessing, model training, evaluation, selection, and serialization).
- Compare a linear model (Logistic Regression) with an ensemble tree-based method (Random Forest).
- Optimize features using z-score normalization to ensure fair model updates.
- Create automated visualization modules displaying confusion matrices, model accuracies, and feature importances.
- Save the best-performing model to enable easy downstream deployment.

---

### 5. Dataset Description
The model utilizes the **Breast Cancer Wisconsin (Diagnostic) Dataset** from Scikit-Learn:
- **Total Samples:** 569 instances
- **Features:** 30 numeric predictive features representing mean, standard error, and "worst" values of cell nucleus characteristics.
- **Classes:** 2 (Malignant: 212 samples, Benign: 357 samples)

#### Extracted Features:
- **Radius:** Distance from the center to points on the perimeter.
- **Texture:** Standard deviation of gray-scale values.
- **Perimeter & Area:** Overall size indicators of cell nuclei.
- **Smoothness:** Local variation in radius lengths.
- **Compactness:** Ratio computed as $\text{perimeter}^2 / \text{area} - 1.0$.
- **Concavity & Concave Points:** Severity and count of concave portions of the contour.
- **Symmetry & Fractal Dimension:** Shape irregularity markers.

---

### 6. Methodology
The machine learning pipeline is structured as follows:

```mermaid
graph TD
    A[Dataset: load_breast_cancer] --> B[Convert to Pandas DataFrame]
    B --> C[Stratified Train-Test Split 80/20]
    C --> D[Fit StandardScaler on Train Data]
    D --> E[Scale Train and Test Data]
    E --> F[Train Logistic Regression]
    E --> G[Train Random Forest Classifier]
    F --> H[Evaluate on Test Set]
    G --> H
    H --> I[Compare F1 Scores / Accuracy]
    I --> J[Select Best Model: Logistic Regression]
    J --> K[Save Best Model to saved_model/ & Generate Graphs]
```

#### A. Data Preprocessing
- **Null Value Inspection:** Scanned features to verify that no values were missing.
- **Feature Scaling:** The features have vastly different scales (e.g., area ranges from 143 to 2500, whereas smoothness ranges from 0.05 to 0.16). To prevent large-scale features from dominating the cost function, we applied Z-score normalization (`StandardScaler`):
  $$z = \frac{x - \mu}{\sigma}$$
- **Data Splitting:** The dataset was split into an 80% training set (455 samples) and a 20% test set (114 samples), stratified by the target label to maintain class distribution.

#### B. Model Building
We implemented two contrasting machine learning algorithms:
1. **Logistic Regression:** A linear classifier that models probabilities using a logistic sigmoid function:
   $$P(Y=1|X) = \frac{1}{1 + e^{-(\beta_0 + \beta_1 X)}}$$
   L2 penalty (Ridge regularization) was applied to prevent overfitting, with maximum iterations set to 10,000 to guarantee gradient descent convergence.
2. **Random Forest Classifier:** An ensemble learning method that constructs a forest of 100 decision trees. It operates by voting on individual tree outputs, reducing variance and mitigating overfitting.

#### C. Model Selection and Evaluation
The model with the highest F1-Score on the test dataset was automatically chosen and saved using the `joblib` serialization library for deployment.

---

### 7. Results and Evaluation

#### Model Performance Comparison:
Both models were tested on the unseen test set of 114 samples. The results are summarized below:

| Metric | Logistic Regression (Selected) | Random Forest Classifier |
| :--- | :---: | :---: |
| **Accuracy** | **98.25%** | 95.61% |
| **Precision** | **98.61%** | 95.89% |
| **Recall** | **98.61%** | 97.22% |
| **F1 Score** | **98.61%** | 96.55% |

#### Logistic Regression Classification Details:
```text
              precision    recall  f1-score   support

   malignant       0.98      0.98      0.98        42
      benign       0.99      0.99      0.99        72

    accuracy                           0.98       114
   macro avg       0.98      0.98      0.98       114
weighted avg       0.98      0.98      0.98       114
```

#### Analysis of Findings:
- **Logistic Regression** achieved an outstanding accuracy of **98.25%**, which is significantly higher than the Random Forest's performance of **95.61%**. Because breast cancer features are often highly correlated and linear combinations of standard deviations and mean boundaries separate the classes well, the linear boundary of Logistic Regression generalizes well.
- **Recall (Sensitivity):** Logistic Regression scored **98.61%** on Benign cases and **97.6%** on Malignant cases, resulting in only **1 false negative** (predicting benign when malignant). This minimizes the risk of missed diagnoses.
- **Feature Importance:** Random Forest analysis identified features such as `worst area`, `worst perimeter`, `worst radius`, and `worst concave points` as the primary discriminators of tumor malignancy.

---

### 8. Conclusion
In this project, we designed and implemented a machine learning pipeline to predict breast cancer tumor classification. Logistic Regression proved to be the superior model, achieving **98.25% accuracy** and an **F1 score of 98.61%**. The pipeline is modular, PEP8 compliant, and fully reproducible. It automates feature normalization, metric reporting, model selection, visualization, and prediction demonstrations, making it suitable for production-level diagnostics.

---

### 9. Future Scope
- **Advanced Optimization:** Utilize cross-validated grid search (`GridSearchCV`) to optimize regularization parameters.
- **Deep Learning Integration:** Train a deep Multi-Layer Perceptron (MLP) model to determine if non-linear structures yield better generalizability.
- **Web Interface:** Construct an API (e.g., using FastAPI) that reads standardized JSON representations of clinical features and returns model classifications.
- **Clinician Explanations:** Integrate SHAP (SHapley Additive exPlanations) or LIME to explain model decisions to oncology specialists.
