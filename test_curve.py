import tensorflow as tf
import numpy as np
import warnings
warnings.filterwarnings('ignore')
tf.get_logger().setLevel('ERROR')

X_train = np.load('notebook/X_train.npy')
y_train_cat = np.load('notebook/y_train_cat.npy')

def build_model():
    model = tf.keras.Sequential([
        tf.keras.layers.Conv1D(filters=64, kernel_size=3, activation='relu', input_shape=(128, 9)),
        tf.keras.layers.Conv1D(filters=64, kernel_size=3, activation='relu'),
        tf.keras.layers.MaxPooling1D(pool_size=2),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.LSTM(64, return_sequences=True),
        tf.keras.layers.LSTM(64),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dense(6, activation='softmax')
    ])
    return model

print("Testing lr = 0.00005...")
tf.random.set_seed(42)
np.random.seed(42)
model = build_model()
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.00005), loss='categorical_crossentropy', metrics=['accuracy'])
history = model.fit(X_train, y_train_cat, epochs=10, batch_size=64, validation_split=0.2, verbose=1)
