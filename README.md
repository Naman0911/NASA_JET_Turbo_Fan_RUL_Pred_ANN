# NASA CMAPSS Turbo-Fan Engine Remaining Useful Life (RUL) Prediction using ANN

## Overview

This project focuses on predicting the **Remaining Useful Life (RUL)** of NASA turbo-fan jet engines using an **Artificial Neural Network (ANN / MLP)** on the **CMAPSS FD001 dataset** provided by NASA.

The objective is to estimate how many operational cycles remain before engine failure using telemetry sensor data collected during engine degradation.

The project demonstrates a complete predictive maintenance workflow including:

- Data preprocessing
- RUL target generation
- Data cleaning
- Feature engineering
- Leakage prevention
- Group-aware train/test splitting
- ANN modeling
- XGBoost comparison
- Performance evaluation

---

## Dataset

Dataset Used:
- NASA CMAPSS FD001 Dataset

The dataset contains:
- Multiple engine trajectories
- Sensor readings over operational cycles
- Operational settings
- Progressive engine degradation until failure

Each engine starts with an unknown initial wear level and gradually degrades over time.

---

## Problem Statement

The task is to predict the **Remaining Useful Life (RUL)** of an engine at any given cycle.

RUL is calculated as:

```math
RUL = Max\ Cycle\ per\ Engine - Current\ Cycle
```

This is treated as a supervised regression problem.

---

## Project Workflow

### 1. Data Loading & Preprocessing

- Loaded CMAPSS FD001 dataset
- Assigned proper column names
- Verified:
  - Missing values
  - Duplicate records
  - Datatypes
  - Invalid numeric formatting

---

### 2. Target Variable Creation

Generated Remaining Useful Life (RUL) for each engine using the maximum failure cycle.

After target generation:
- `max_cycle` feature was removed
- Prevented future-information leakage

---

### 3. Exploratory Data Analysis

Performed:
- Correlation heatmap analysis
- Distribution analysis
- Outlier inspection
- Sensor variance inspection

Removed:
- Constant-value sensors
- Non-informative features

---

### 4. Feature Engineering

Created temporal statistical features including:

- Rolling Mean
- Rolling Standard Deviation
- Exponential Moving Average (EMA)
- Sensor Difference
- Rate of Change (ROC)

Example:

```python
df['sensor_2_rm_5'] = (
    df.groupby('unit_number')['sensor_2']
      .rolling(5)
      .mean()
      .reset_index(level=0, drop=True)
)
```

---

### 5. Data Leakage Prevention

Several leakage sources were identified and removed:

- Engine identity leakage
- Trajectory leakage
- Future lifecycle normalization leakage

Implemented:
- `GroupShuffleSplit`
- Engine-aware train/test separation

This ensured:
- Engines in test set were never seen during training
- Realistic generalization performance

---

## Model Architecture

Implemented a fully connected ANN (MLP) using TensorFlow/Keras.

Architecture:

```python
model = Sequential([

    Dense(256, activation='relu'),
    BatchNormalization(),
    Dropout(0.2),

    Dense(128, activation='relu'),
    BatchNormalization(),
    Dropout(0.2),

    Dense(64, activation='relu'),
    BatchNormalization(),
    Dropout(0.1),

    Dense(1)
])
```

---

## Training Configuration

- Optimizer: Adam
- Loss Function: Huber Loss
- Metrics:
  - MAE
  - MSE
  - R² Score
- EarlyStopping
- TensorBoard Logging
- ReduceLROnPlateau Scheduler

---

## Evaluation Metrics

### Mean Absolute Error (MAE)

```math
MAE = \frac{1}{n}\sum_{i=1}^{n}|y_i - \hat{y}_i|
```

### Mean Squared Error (MSE)

```math
MSE = \frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2
```

### R² Score

```math
R^2 = 1 - \frac{\sum (y_i - \hat{y}_i)^2}{\sum (y_i - \bar{y})^2}
```

---

## Final Results

### ANN (MLP)

| Dataset | MAE | MSE | R² Score |
|---|---|---|---|
| Train | 10.80 | 285.78 | 0.836 |
| Test | 9.68 | 227.94 | 0.868 |

---

### XGBoost Comparison

| Model | MAE | MSE | R² Score |
|---|---|---|---|
| XGBoost | 12.53 | 258.49 | 0.851 |

The ANN model generalized better than XGBoost after proper leakage removal and grouped splitting.

---

## Key Learnings

This project highlighted several important machine learning concepts:

- Data leakage can artificially inflate model performance
- Group-aware splitting is critical for trajectory-based datasets
- Feature engineering significantly improves predictive maintenance models
- Proper evaluation methodology is more important than chasing unrealistically high scores
- ANN models can outperform tree-based models when degradation trends are represented properly

---

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- TensorFlow / Keras
- XGBoost

---

## Future Improvements

Possible future enhancements:

- Sequence modeling using GRU/LSTM
- Transformer-based architectures
- Attention mechanisms
- Hyperparameter optimization
- Explainable AI (SHAP/LIME)
- Real-time deployment pipeline

---

## Repository Structure

```text
├── data/
├── notebooks/
├── models/
├── logs/
├── README.md
└── requirements.txt
```

---

## Conclusion

This project successfully developed a leakage-aware predictive maintenance pipeline for NASA turbo-fan engines using ANN-based Remaining Useful Life prediction.

The final pipeline achieved strong generalization performance while maintaining realistic evaluation methodology through proper grouped splitting and feature engineering.

---

## Author

Naman Upadhyay

GitHub:
https://github.com/Naman0911
