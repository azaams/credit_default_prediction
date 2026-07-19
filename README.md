# Credit Default Prediction Pipeline

## Overview

This repository contains an end-to-end machine learning pipeline for predicting credit card defaults. The project implements a structured, object-oriented approach to data ingestion, preprocessing, feature engineering, model training, and evaluation. It addresses class imbalances using Synthetic Minority Over-sampling Technique (SMOTE) and trains optimized ensemble models (Random Forest and XGBoost).

## Project Structure

* `tes_enhanced.py`: The core Python script containing the `CreditDefaultPipeline` class. This handles all aspects of the machine learning workflow.
* `dataset/`: Directory intended to contain the training and testing datasets (`train.csv` and `test.csv`).
* `Credit_Default.ipynb`: Jupyter Notebook detailing exploratory data analysis (EDA), prototyping, and additional insights.

## Architecture and Workflow

The `CreditDefaultPipeline` encapsulates the following logical steps:

1. **Data Ingestion (`load_data`)**: Loads the datasets and standardizes column names for consistency (e.g., mapping `PAY_0` to `PAY_SEPT`).
2. **Data Cleansing (`clean_data`)**: Addresses data quality issues, such as replacing anomalous categorical values in features like `EDUCATION` and `MARRIAGE`.
3. **Feature Engineering (`feature_engineering`)**: Derives domain-specific predictive features:
    * `DELAYED_MONTHS`: Aggregate count of delayed payments across historical months.
    * `UTIL_X`: Credit utilization ratio per month, capped to limit the influence of extreme outliers.
    * `MEAN_BILL_AMT` / `MEAN_PAY_AMT`: Average billing and payment amounts over the historical period.
4. **Data Preparation (`prepare_data`)**: Splits data into training and validation sets with stratification. Applies SMOTE to the training set to mitigate target variable imbalance and uses `StandardScaler` for feature normalization.
5. **Model Training (`train_models`)**: Trains two primary classifiers:
    * `RandomForestClassifier`: Configured for parallel execution and depth control.
    * `XGBClassifier`: Tuned with learning rate adjustments and positive class scaling weights.
6. **Evaluation (`evaluate`)**: Assesses model performance on the validation set using F1-Score and ROC-AUC metrics.
7. **Prediction Generation (`generate_predictions`)**: Generates default probability predictions for the unseen test set using the best-performing model (XGBoost) and outputs a `submission.csv` file.

## Requirements

Ensure the following dependencies are installed in your Python environment:

* Python 3.8+
* pandas
* numpy
* scikit-learn
* imbalanced-learn
* xgboost

Dependencies can be installed via pip:

```bash
pip install pandas numpy scikit-learn imbalanced-learn xgboost
```

## Usage

To execute the full machine learning pipeline, ensure your training and testing data are placed in the `dataset/` directory and run the main script:

```bash
python tes_enhanced.py
```

The script will output progress logs to the console, print the evaluation metrics, and generate a `submission.csv` file containing the final predictions.
