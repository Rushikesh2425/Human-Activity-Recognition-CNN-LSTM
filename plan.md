# Human Activity Recognition — CNN-LSTM Project Plan

## Project Overview

CNN-LSTM model for Human Activity Recognition using the UCI HAR dataset. 
Jupyter notebook handles the data pipeline, training, and model export. 
Streamlit dashboard loads the saved model for interactive prediction.

---

## Project Structure

```text
Human Activity Recognition/
│
├── plan.md                                 ← this file
│
├── notebook/
│   └── Human_Activity_Recognition.ipynb   ← PRIMARY ARTIFACT (CNN-LSTM)
│
├── model/                                  ← created by notebook at runtime
│   ├── human_activity_model.keras
│   ├── X_test.npy
│   ├── y_test.npy
│   └── label_classes.npy
│
├── data/
│   └── dataset/                            ← UCI HAR unzipped here by notebook
│
├── dashboard/
│   └── app.py                              ← Streamlit dashboard
│
└── requirements.txt
```

---

## Pipeline Flow

```
DATASET
   │
   ▼
DATA PREPROCESSING
   │
   ▼
FEATURE ENGINEERING
   │
   ▼
CNN + LSTM
   │
   ▼
MODEL TRAINING
   │
   ▼
MODEL EVALUATION
   │
   ┌────────┴────────┐
   ▼                 ▼
NOTEBOOK         SAVED MODEL
   │                 │
   │                 ▼
   │             DASHBOARD
   │                 │
   └────────┐  ┌─────┘
            ▼  ▼
          RESULTS
```

---

## Notebook Sections

### 1. Introduction
- Problem statement
- Objective
- Human Activity Recognition concept

### 2. Import Libraries
```python
numpy, pandas, matplotlib, seaborn, scikit-learn, tensorflow
```

### 3. Dataset
- Download UCI HAR Dataset (wget / urllib)
- Display sample records
- Show dataset dimensions — Train: `(7352, 562)` | Test: `(2947, 562)`
- Show 6 activity classes: Walking, Walking Upstairs, Walking Downstairs,
  Sitting, Standing, Laying

### 4. Data Preprocessing
- Missing-value check
- Normalization (StandardScaler)
- Label encoding
- Reshape raw signals → `(samples, 128, 9)` for CNN-LSTM
- Train/test split (UCI HAR pre-defined subject split)

### 5. Exploratory Data Analysis
- Activity distribution bar chart
- Sensor signal plots (9 channels × 128 timesteps)
- Sample activity sequences comparison

### 6. CNN-LSTM Architecture

```
Input  (128, 9)
  ↓
Conv1D(64) + BatchNorm + MaxPooling + Dropout(0.25)
  ↓
Conv1D(128) + BatchNorm + MaxPooling + Dropout(0.25)
  ↓
LSTM(128)
  ↓
Dropout(0.5)
  ↓
Dense(64, relu)
  ↓
Dense(6, softmax)
```

Total parameters: ~167,494

### 7. Model Training

| Parameter     | Value                           |
|---------------|---------------------------------|
| Epochs        | 50 (EarlyStopping patience=10)  |
| Batch size    | 64                              |
| Learning rate | 0.001 (ReduceLROnPlateau)       |
| Dropout       | 0.25 (CNN) / 0.5 (LSTM)        |
| Optimizer     | Adam                            |
| Loss          | Categorical cross-entropy       |

### 8. Training Results
- Accuracy curve (train vs validation)
- Loss curve (train vs validation)

### 9. Model Evaluation
- Accuracy, Precision, Recall, F1-Score
- Confusion matrix heatmap
- Full classification report

### 10. Prediction

```
Actual Activity:    Walking
Predicted Activity: Walking
Confidence:         94.2%
```

- Probability bar chart for all 6 classes

### 11. Save Model
```python
model.save('../model/human_activity_model.keras')
np.save('../model/X_test.npy', X_test)
np.save('../model/y_test.npy', y_test)
np.save('../model/label_classes.npy', label_classes)
```

---

## Dashboard (`dashboard/app.py`)

Built with **Streamlit**. Loads the saved model — does NOT retrain.

| Page                | Content                                      |
|---------------------|----------------------------------------------|
| Overview            | Project summary, architecture diagram        |
| Predict Sample      | Sensor signal plot + live prediction         |
| Model Performance   | Confusion matrix + per-class metrics table   |

---

## Implementation Order

1. `requirements.txt`
2. Notebook — Sections 1–4 (data pipeline)
3. Notebook — Section 5 (EDA)
4. Notebook — Sections 6–8 (model + training)
5. Notebook — Sections 9–11 (evaluation + export)
6. `dashboard/app.py`
7. End-to-end verification

---

## Verification Checklist

- [ ] Dataset downloads and parses correctly
- [ ] `X_train.shape == (7352, 128, 9)` after reshape
- [ ] Model summary shows ~167K parameters
- [ ] Training converges before epoch 50
- [ ] Test accuracy ≥ 90% (expected: 93–96%)
- [ ] `human_activity_model.keras` saved successfully
- [ ] Dashboard loads without errors
- [ ] Random sample prediction displays correctly
- [ ] Confusion matrix page renders

---

## Dependencies

```text
numpy>=1.24
pandas>=2.0
matplotlib>=3.7
seaborn>=0.12
scikit-learn>=1.3
tensorflow>=2.13
streamlit>=1.28
plotly>=5.17
```
