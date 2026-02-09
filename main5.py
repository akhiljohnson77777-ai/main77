import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import keras
import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as pit

(x__train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load.data()

x__train, y_train / 255.0, x_test /255.0

model = models.Sequential(
    [layers.Flatten(input_shape = (28,28)),
     layers.Dense(128, activation = "relu"),
     layers.Dense(10, activation = "softmax"),])
model.compile(optimizer = "adam", loss = "sparse_categorical_crossentrophy", metrics = ["accuracy"])
model.fit(x__train, y_train, epochs = 5)

test_loss, test_acc = model.evaluate(x_test, y_test)
print("\nTest accuracy:", test_acc)


predictions = model.predict(x_test)


plt.imshow(x_test[0], cmap = plt.cm.binary)
plt.title(f"Predicted Label: {predictions[0].argmax()}")
plt.show()