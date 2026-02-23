import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import os

# --- Load the engineered data ---
DATA_FOLDER = 'data_collection'
engineered_data_path = os.path.join(DATA_FOLDER, 'engineered_data.csv')

if not os.path.exists(engineered_data_path):
    print(f"Error: The engineered data file was not found at {engineered_data_path}.")
    exit()

df = pd.read_csv(engineered_data_path)

# --- Prepare data for training ---
X = df.drop('label', axis=1) # Features
y = df['label'] # Target labels

# --- Split the data into training and testing sets ---
# 80% of the data is for training, 20% for testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- Initialize and train the model ---
print("Training the RandomForestClassifier model...")
# n_estimators=100 means the model will build 100 decision trees
# n_jobs=-1 tells it to use all available CPU cores for faster training
model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)
print("Training complete.")

# --- Evaluate the model ---
print("Evaluating the model...")
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
conf_matrix = confusion_matrix(y_test, y_pred)

print(f"\nModel Accuracy: {accuracy * 100:.2f}%")
print("\nConfusion Matrix:")
print(conf_matrix)

# --- Save the trained model ---
MODEL_DIR = 'trained_model'
if not os.path.exists(MODEL_DIR):
    os.makedirs(MODEL_DIR)

MODEL_FILE = os.path.join(MODEL_DIR, 'gesture_model.joblib')
joblib.dump(model, MODEL_FILE)

print(f"\nTrained model saved to {MODEL_FILE}")