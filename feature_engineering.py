import pandas as pd
import numpy as np
import os

# --- Load the raw data ---
DATA_FOLDER = 'data_collection'
raw_data_path = os.path.join(DATA_FOLDER, 'landmark_data.csv')

# Ensure the file exists before attempting to read
if not os.path.exists(raw_data_path):
    print(f"Error: The file {raw_data_path} was not found.")
    exit()

df = pd.read_csv(raw_data_path)

# --- CORRECTED: Convert all feature columns to numeric data types ---
# This is the key fix for the TypeError
feature_cols = df.columns.drop('label')
df[feature_cols] = df[feature_cols].apply(pd.to_numeric, errors='coerce')
# Drop any rows that might have non-numeric values after conversion
df = df.dropna()
df = df.reset_index(drop=True)

# --- Feature Engineering Logic ---
def create_engineered_features(features_df):
    engineered_features = []
    
    # Process each row (frame) of landmark data
    for _, row in features_df.iterrows():
        # Reshape 63 values (21 landmarks * 3 coords) into a 21x3 array
        landmark_coords = row.values.reshape(21, 3)
        
        # --- Feature 1: Normalize Coordinates to a Reference Point ---
        # The wrist (landmark 0) is a great reference point
        wrist_coords = landmark_coords[0]
        normalized_coords = landmark_coords - wrist_coords
        
        # --- Feature 2: Euclidean Distances from Reference Point ---
        # Calculate distances from the wrist to all other 20 landmarks
        distances_from_wrist = np.linalg.norm(normalized_coords[1:], axis=1)
        
        # --- Feature 3: Distances Between Key Fingertips ---
        # This captures the overall hand shape (e.g., open vs. closed hand)
        distances_fingertips = []
        fingertip_indices = [4, 8, 12, 16, 20]
        for i in range(len(fingertip_indices)):
            for j in range(i + 1, len(fingertip_indices)):
                dist = np.linalg.norm(normalized_coords[fingertip_indices[i]] - normalized_coords[fingertip_indices[j]])
                distances_fingertips.append(dist)

        # --- Feature 4: Finger Angles (Vector-based) ---
        # This captures the pose of each finger (e.g., straight, bent)
        finger_angles = []
        # Define the finger segments using landmark indices
        finger_segments = [(0, 1, 2, 3, 4), (0, 5, 6, 7, 8), (0, 9, 10, 11, 12), (0, 13, 14, 15, 16), (0, 17, 18, 19, 20)]
        
        for segment in finger_segments:
            # Create vectors for each segment of the finger
            for i in range(1, len(segment) - 1):
                # Vector from proximal joint to middle joint
                v1 = normalized_coords[segment[i]] - normalized_coords[segment[i-1]]
                # Vector from middle joint to distal joint
                v2 = normalized_coords[segment[i+1]] - normalized_coords[segment[i]]
                
                # Calculate the angle between the two vectors
                angle = np.degrees(np.arccos(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6))) # 1e-6 for stability
                finger_angles.append(angle)

        # --- Combine all features into a single list ---
        all_features = np.concatenate([
            distances_from_wrist,
            distances_fingertips,
            finger_angles
        ]).tolist()

        engineered_features.append(all_features)
        
    return pd.DataFrame(engineered_features)

# --- Run the feature engineering ---
print("Engineering advanced features...")
# Pass the features dataframe without the 'label' column
engineered_df = create_engineered_features(df.drop('label', axis=1))

# --- Add labels back to the new dataframe ---
engineered_df['label'] = df['label']

# --- Save the engineered features to a new file ---
engineered_data_path = os.path.join(DATA_FOLDER, 'engineered_data.csv')
engineered_df.to_csv(engineered_data_path, index=False, header = False)
print(f"Advanced engineered features saved to {engineered_data_path}")