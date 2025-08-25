import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

def load_data(csv_path="../data/landmark_data.csv"):
    # Ensure pandas reads only ONE header row
    df = pd.read_csv(csv_path, header=0)

    # Drop rows where label is literally "label" (duplicate header issue)
    df = df[df["label"] != "label"]

    # Split features and labels
    X = df.drop("label", axis=1).astype(float).values
    y = df["label"].values

    # Normalize features
    X = X / np.max(X)

    # Encode labels
    enc = LabelEncoder()
    y = enc.fit_transform(y)

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    return X_train, X_test, y_train, y_test, enc

if __name__ == "__main__":
    X_train, X_test, y_train, y_test, enc = load_data()
    print("Train set:", X_train.shape, y_train.shape)
    print("Test set:", X_test.shape, y_test.shape)
    print("Classes:", enc.classes_)
