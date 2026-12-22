import time, sys, numpy as np
import tensorflow as tf
tf.config.experimental.enable_op_determinism()
def fit(n, seed):
    tf.keras.utils.set_random_seed(seed)
    x = np.random.rand(n, 10, 8).astype("float32"); y = np.random.rand(n).astype("float32")
    m = tf.keras.Sequential([tf.keras.layers.LSTM(64, input_shape=(10, 8)), tf.keras.layers.Dense(1)])
    m.compile(optimizer="adam", loss="mse")
    t = time.process_time(); w = time.time()
    m.fit(x, y, epochs=20, batch_size=16, verbose=0); p = m.predict(np.random.rand(21, 10, 8).astype("float32"), verbose=0)
    return time.process_time() - t, time.time() - w
for n in (490, 490, 490, 240, 240, 990, 2080):
    c, w = fit(n, 1); print(f"n_treino={n}: cpu={c:.2f}s parede={w:.2f}s", flush=True)
