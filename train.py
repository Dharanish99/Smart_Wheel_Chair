import os
from preprocess import load_data
from model import create_model

def train_model():
    X_train, X_test, y_train, y_test, encoder = load_data()

    input_shape = (X_train.shape[1], 1)
    num_classes = len(encoder.classes_)

    model = create_model(input_shape, num_classes)

    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=20,
        batch_size=32
    )

    # Save model
    os.makedirs("../saved_models", exist_ok=True)
    model.save("../saved_models/gesture_cnn.h5")

    return history, encoder

if __name__ == "__main__":
    train_model()
