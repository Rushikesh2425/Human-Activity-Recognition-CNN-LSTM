import tensorflow as tf

model = tf.keras.Sequential([tf.keras.layers.Dense(1)])
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001))
try:
    print(type(model.optimizer.learning_rate))
    tf.keras.backend.set_value(model.optimizer.learning_rate, 0.002)
    print("set_value worked")
except Exception as e:
    print("set_value failed:", e)

try:
    model.optimizer.learning_rate = 0.002
    print("direct assignment worked")
except Exception as e:
    print("direct assignment failed:", e)
