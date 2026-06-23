# Bank Marketing Analysis with Amazon SageMaker

This repository contains an end-to-end machine learning workflow to analyze and predict customer behavior for a bank marketing campaign using Amazon SageMaker. 

The primary objective is to predict whether a customer will subscribe to a term deposit based on the Bank Marketing dataset, and to evaluate the model's fairness and interpretability using SageMaker Clarify.



## Key Concepts

This repository cover several crucial aspects of moving machine learning models from experimentation to production:

- **Production Readiness vs. Local Environments:** Understanding the limitations of static, local environments (like Google Colab) compared to SageMaker, which provides the robust infrastructure needed to create accessible, highly scalable real-time inference endpoints.
- **SageMaker Fundamentals:** An overview of setting up and operating SageMaker, including configuring domains, user profiles, and spaces.
- **Containers & SDKs:** How SageMaker manages dependencies via Docker containers (like the built-in XGBoost container) and how to seamlessly interact with deployed endpoints using the SageMaker Python SDK and `boto3`.
- **Specialized Features:** Utilizing SageMaker Clarify for model explainability and bias detection, as well as an introduction to automating ML workflows with SageMaker Pipelines.

## Overview of the Workflow

The `bank-analysis.ipynb` Jupyter Notebook walks through the following end-to-end steps:

### 1. Data Ingestion & Preprocessing
- **S3 Upload:** Uploads local raw data (e.g., `bank-full.csv`) to an Amazon S3 bucket.
- **Exploration:** Inspects the dataset consisting of categorical features (job, marital status, education, etc.) and numerical features (age, balance, etc.).
- **Transformation:** 
  - Converts the target variable `y` to binary (1 for 'yes', 0 for 'no').
  - One-hot encodes the categorical features.
  - Normalizes the numerical features using `StandardScaler`.
- **Splitting:** Divides the dataset into training and validation sets. These are formatted to meet the requirements of the SageMaker built-in XGBoost algorithm (labels in the first column, no headers) and stored back into S3.

### 2. Model Training & Tuning
- **Algorithm:** Uses the built-in SageMaker XGBoost container (`binary:logistic` objective).
- **Hyperparameter Tuning:** Employs `HyperparameterTuner` to run multiple training jobs in parallel and find the optimal combination of parameters, including:
  - `max_depth`, `eta` (learning rate), `min_child_weight`, `subsample`, and `colsample_bytree`.
- **Metric:** The tuner maximizes the validation Area Under the ROC Curve (AUC).

### 3. Deployment & Inference
- **Endpoint Creation:** Deploys the best estimator from the hyperparameter tuning job to a real-time SageMaker endpoint (`xgboost-bank-marketing-endpoint`) hosted on an `ml.m5.large` instance.
- **Evaluation:** Evaluates the model by sending the test set to the endpoint via `boto3`, capturing predictions, and calculating metrics:
  - Accuracy, Precision, Recall, F1 Score, and ROC AUC.

### 4. Bias and Explainability Analysis (SageMaker Clarify)
The workflow includes rigorous fairness and transparency checks using SageMaker Clarify on an `ml.t3.medium` instance:
- **Pre-training Bias Analysis:** Checks the training data for inherent biases regarding specific features (e.g., `marital` status).
- **Post-training Bias Analysis:** Assesses if the model's predictions exhibit bias against certain groups.
- **Model Explainability (SHAP):** Calculates SHapley Additive exPlanations (SHAP) values to determine which features most significantly influence the model's predictions.

## Requirements

To run this notebook, you will need:
- An AWS account with permissions to use Amazon SageMaker, S3, and related services.
- `boto3` and `sagemaker` Python libraries installed.
- `pandas`, `numpy`, and `scikit-learn` for local preprocessing.

## Usage

1. Configure your AWS credentials and region.
2. Update the S3 `bucket_name` in the notebook to an existing bucket in your AWS account.
3. Place the Bank Marketing dataset files (e.g., `bank-full.csv`) in the same directory as the notebook.
4. Run all cells in `bank-analysis.ipynb`.
