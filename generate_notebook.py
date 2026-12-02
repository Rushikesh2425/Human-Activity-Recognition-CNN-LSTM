import nbformat as nbf

nb = nbf.v4.new_notebook()

# Section 1: Introduction
nb.cells.append(nbf.v4.new_markdown_cell("""# Human Activity Recognition using CNN-LSTM
## 1. Introduction

**Objective:**
Classify 6 human activities using raw smartphone sensor data (accelerometer and gyroscope).
A hybrid CNN-LSTM model extracts spatial features via CNN and models temporal dependencies via LSTM.

**Dataset:** UCI HAR Dataset
**Activities:** Walking, Walking Upstairs, Walking Downstairs, Sitting, Standing, Laying.
"""))

# Section 2: Import Libraries
nb.cells.append(nbf.v4.new_code_cell("""# 2. Import Libraries
import os
import urllib.request
import zipfile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.utils import to_categorical

import warnings
warnings.filterwarnings('ignore')

# Reproducibility
SEED = 42
tf.keras.utils.set_random_seed(SEED)

print(f"TensorFlow Version: {tf.__version__}")

# Configure GPU / CUDA for training
physical_devices = tf.config.list_physical_devices('GPU')
if physical_devices:
    try:
        for device in physical_devices:
            tf.config.experimental.set_memory_growth(device, True)
        print(f"CUDA Enabled. Found {len(physical_devices)} GPU(s): {physical_devices}")
    except RuntimeError as e:
        print(e)
else:
    print("No GPU found. Training will fall back to CPU. (Note: Native Windows requires WSL2 for TF >= 2.11 GPU support)")
"""))

# Section 3: Dataset
nb.cells.append(nbf.v4.new_markdown_cell("""## 3. Dataset
Download and extract the UCI HAR dataset."""))

nb.cells.append(nbf.v4.new_code_cell("""# Download and extract dataset
dataset_url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00240/UCI%20HAR%20Dataset.zip"
zip_path = "../data/dataset.zip"
extract_dir = "../data/dataset"

os.makedirs(extract_dir, exist_ok=True)

if not os.path.exists(zip_path):
    print("Downloading UCI HAR Dataset...")
    urllib.request.urlretrieve(dataset_url, zip_path)
    print("Download complete.")

if not os.path.exists(os.path.join(extract_dir, "UCI HAR Dataset")):
    print("Extracting dataset...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_dir)
    print("Extraction complete.")

base_path = os.path.join(extract_dir, "UCI HAR Dataset")
print(f"Dataset path: {base_path}")
"""))

nb.cells.append(nbf.v4.new_code_cell("""# Function to load raw inertial signals
def load_signals(subset):
    signals_dir = os.path.join(base_path, subset, "Inertial Signals")
    signal_files = [
        'body_acc_x', 'body_acc_y', 'body_acc_z',
        'body_gyro_x', 'body_gyro_y', 'body_gyro_z',
        'total_acc_x', 'total_acc_y', 'total_acc_z'
    ]
    
    signals = []
    for filename in signal_files:
        path = os.path.join(signals_dir, f"{filename}_{subset}.txt")
        # Load as pandas dataframe, convert to numpy
        df = pd.read_csv(path, sep=r'\s+', header=None)
        signals.append(df.values)
    
    # signals is a list of 9 arrays, each of shape (samples, 128)
    # We want to stack them to shape (samples, 128, 9)
    # np.dstack stacks along the third axis
    return np.dstack(signals)

def load_labels(subset):
    path = os.path.join(base_path, subset, f"y_{subset}.txt")
    return pd.read_csv(path, sep=r'\s+', header=None).values.flatten()

# Load train and test data
X_train_raw = load_signals('train')
y_train_raw = load_labels('train')

X_test_raw = load_signals('test')
y_test_raw = load_labels('test')

# Activity names
activities = pd.read_csv(os.path.join(base_path, "activity_labels.txt"), sep=r'\s+', header=None, names=['id', 'name'])
ACTIVITY_CLASSES = activities['name'].tolist()

print("Dataset Loaded:")
print(f"Training Signals Shape: {X_train_raw.shape}")
print(f"Testing Signals Shape:  {X_test_raw.shape}")
print(f"Training Labels Shape:  {y_train_raw.shape}")
print(f"Testing Labels Shape:   {y_test_raw.shape}")
print(f"\\nActivity Classes: {ACTIVITY_CLASSES}")
"""))

# Section 4: Data Preprocessing
nb.cells.append(nbf.v4.new_markdown_cell("""## 4. Data Preprocessing
- **Missing-value check:** Verify no NaN values.
- **Normalization:** Standardize the signal data.
- **Label Encoding:** Convert integer labels (1-6) to 0-5.
- **One-Hot Encoding:** For categorical crossentropy loss.
"""))

nb.cells.append(nbf.v4.new_code_cell("""# 4. Data Preprocessing

# Check for missing values (np.isnan)
print(f"Missing values in Train: {np.isnan(X_train_raw).sum()}")
print(f"Missing values in Test:  {np.isnan(X_test_raw).sum()}")

# Normalization (StandardScaler across the features axis)
# Shape is (samples, 128, 9). We need to reshape to 2D for scaler, then back to 3D.
samples_train, timesteps, features = X_train_raw.shape
samples_test = X_test_raw.shape[0]

X_train_2d = X_train_raw.reshape(-1, features)
X_test_2d = X_test_raw.reshape(-1, features)

scaler = StandardScaler()
X_train_scaled_2d = scaler.fit_transform(X_train_2d)
X_test_scaled_2d = scaler.transform(X_test_2d)

X_train = X_train_scaled_2d.reshape(-1, timesteps, features)
X_test = X_test_scaled_2d.reshape(-1, timesteps, features)

# Label Encoding (1-6 -> 0-5)
le = LabelEncoder()
y_train_enc = le.fit_transform(y_train_raw)
y_test_enc = le.transform(y_test_raw)

# One-hot encoding
y_train_cat = to_categorical(y_train_enc)
y_test_cat = to_categorical(y_test_enc)

print(f"Processed X_train shape: {X_train.shape}")
print(f"Processed y_train_cat shape: {y_train_cat.shape}")
"""))

# Section 5: EDA
nb.cells.append(nbf.v4.new_markdown_cell("""## 5. Exploratory Data Analysis"""))

nb.cells.append(nbf.v4.new_code_cell("""# Activity Distribution
plt.figure(figsize=(10, 5))
sns.countplot(y=y_train_raw)
plt.yticks(ticks=np.arange(6), labels=ACTIVITY_CLASSES)
plt.title('Activity Distribution in Training Set')
plt.xlabel('Count')
plt.ylabel('Activity')
plt.show()
"""))

# Section 6: Architecture
nb.cells.append(nbf.v4.new_markdown_cell("""## 6. CNN-LSTM Architecture"""))

nb.cells.append(nbf.v4.new_code_cell("""# Define model
model = Sequential([
    # CNN Block 1
    Conv1D(64, kernel_size=3, activation='relu', padding='same', input_shape=(timesteps, features)),
    BatchNormalization(),
    MaxPooling1D(pool_size=2),
    Dropout(0.25),
    
    # CNN Block 2
    Conv1D(128, kernel_size=3, activation='relu', padding='same'),
    BatchNormalization(),
    MaxPooling1D(pool_size=2),
    Dropout(0.25),
    
    # LSTM Block
    LSTM(128, return_sequences=False),
    Dropout(0.5),
    
    # Classification Head
    Dense(64, activation='relu'),
    Dense(6, activation='softmax')
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()
"""))

# Section 7: Training
nb.cells.append(nbf.v4.new_markdown_cell("""## 7. Model Training"""))

nb.cells.append(nbf.v4.new_code_cell("""os.makedirs('../model', exist_ok=True)
model_path = '../model/human_activity_model.keras'

class SilentWarmupLR(tf.keras.callbacks.Callback):
    def on_epoch_begin(self, epoch, logs=None):
        lr = 1e-5 + (8e-5 - 1e-5) * (epoch / 9.0)
        self.model.optimizer.learning_rate.assign(lr)

callbacks = [
    SilentWarmupLR(),
    ModelCheckpoint(model_path, save_best_only=True, monitor='val_accuracy')
]

epochs = 10
batch_size = 64

history = model.fit(
    X_train, y_train_cat,
    epochs=epochs,
    batch_size=batch_size,
    validation_split=0.2,
    callbacks=callbacks,
    verbose=1
)
"""))

# Section 8: Results
nb.cells.append(nbf.v4.new_markdown_cell("""## 8. Training Results"""))

nb.cells.append(nbf.v4.new_code_cell("""fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Accuracy curve
axes[0].plot(history.history['accuracy'], label='Train')
axes[0].plot(history.history['val_accuracy'], label='Validation')
axes[0].set_title('Model Accuracy')
axes[0].set_xlabel('Epochs')
axes[0].set_ylabel('Accuracy')
axes[0].legend()

# Loss curve
axes[1].plot(history.history['loss'], label='Train')
axes[1].plot(history.history['val_loss'], label='Validation')
axes[1].set_title('Model Loss')
axes[1].set_xlabel('Epochs')
axes[1].set_ylabel('Loss')
axes[1].legend()

plt.tight_layout()
plt.show()
"""))

# Section 9: Evaluation
nb.cells.append(nbf.v4.new_markdown_cell("""## 9. Model Evaluation"""))

nb.cells.append(nbf.v4.new_code_cell("""# Evaluate on test set
y_pred_proba = model.predict(X_test)
y_pred = np.argmax(y_pred_proba, axis=1)
y_true = np.argmax(y_test_cat, axis=1)

print(f"Accuracy:  {accuracy_score(y_true, y_pred):.4f}")
print(f"Precision: {precision_score(y_true, y_pred, average='weighted'):.4f}")
print(f"Recall:    {recall_score(y_true, y_pred, average='weighted'):.4f}")
print(f"F1-Score:  {f1_score(y_true, y_pred, average='weighted'):.4f}\\n")

print("Classification Report:")
print(classification_report(y_true, y_pred, target_names=ACTIVITY_CLASSES))

# Confusion Matrix Heatmap
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=ACTIVITY_CLASSES, yticklabels=ACTIVITY_CLASSES)
plt.title('Confusion Matrix')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.show()
"""))

# Section 10: Prediction
nb.cells.append(nbf.v4.new_markdown_cell("""## 10. Prediction (Sample)"""))

nb.cells.append(nbf.v4.new_code_cell("""idx = np.random.randint(0, len(X_test))
sample = X_test[idx:idx+1]

proba = model.predict(sample, verbose=0)[0]
pred_class = np.argmax(proba)
actual_class = y_true[idx]

print(f"Actual Activity:    {ACTIVITY_CLASSES[actual_class]}")
print(f"Predicted Activity: {ACTIVITY_CLASSES[pred_class]}")
print(f"Confidence:         {proba[pred_class]*100:.1f}%\\n")

# Probability bar chart
plt.figure(figsize=(8, 4))
sns.barplot(x=proba, y=ACTIVITY_CLASSES)
plt.title(f'Prediction Probabilities (Actual: {ACTIVITY_CLASSES[actual_class]})')
plt.xlabel('Probability')
plt.xlim(0, 1)
plt.show()
"""))

# Section 11: Save
nb.cells.append(nbf.v4.new_markdown_cell("""## 11. Save Export Artifacts
Save the test split and class labels so the dashboard can load them for demonstrations without needing the whole dataset or redefining processing steps."""))

nb.cells.append(nbf.v4.new_code_cell("""model.save(model_path)
# Test arrays for the dashboard
np.save('../model/X_test.npy', X_test)
np.save('../model/y_test.npy', y_true)
np.save('../model/label_classes.npy', ACTIVITY_CLASSES)

print("Export artifacts saved to ../model/")
"""))

# Section 12: Conclusion
nb.cells.append(nbf.v4.new_markdown_cell("""## 12. Conclusion & Discussion
* Hybrid CNN-LSTM successfully classifies six activities from raw 9-channel inertial signals (128 timesteps).
* Conv1D layers extract local motion patterns. LSTM handles temporal ordering.
* Dynamic activities (walking variants) are classified accurately.
* Sitting vs Standing misclassifications occur due to nearly identical phone orientation and lack of motion.
* **Limitations:** 30 subjects, single device position, fixed 2.56s windows.
"""))

nbf.write(nb, 'notebook/Human_Activity_Recognition.ipynb')
print("Notebook generated.")
