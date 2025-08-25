import tensorflow as tf
from preprocess import load_data
from sklearn.metrics import classification_report

# Load data
X_train, X_test, y_train, y_test, encoder = load_data()

# Load model
model = tf.keras.models.load_model("../saved_models/gesture_cnn.h5")

# Evaluate
y_pred = model.predict(X_test).argmax(axis=1)

print("Classification Report:")
print(classification_report(y_test, y_pred, target_names=encoder.classes_))
