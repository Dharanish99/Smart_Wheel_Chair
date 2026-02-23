import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.utils import to_categorical

# Load CSV
df = pd.read_csv(r"C:\Users\R.P.DHARANISHPURUSOH\wheel_chair_project\data_collection\landmark_data.csv")

# Features (21 landmarks × 3 coords)
X = df.drop("label", axis=1).values
X = X.reshape(-1, 21, 3, 1)  # shape: (samples, 21, 3, 1)

# Labels
le = LabelEncoder()
y = le.fit_transform(df["label"])   # encode labels 0..N
y = to_categorical(y)  # one-hot

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
