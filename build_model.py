import os
import cv2
import numpy as np
import joblib
import json
from sklearn.ensemble import RandomForestClassifier
from hmra.feature_extractor import get_contour_features, get_landmark_features

# --- Dataset path ---
dataset_path = "Dataset"  # make sure this folder exists with subfolders for each mudra
X, y = [], []

# Sort folder names to ensure consistent indexing
mudra_folders = sorted(os.listdir(dataset_path))
mudra_classes = {i: folder for i, folder in enumerate(mudra_folders)}

# --- Extract features and labels ---
for label_idx, mudra in mudra_classes.items():
    mudra_folder = os.path.join(dataset_path, mudra)
    for img_file in os.listdir(mudra_folder):
        img_path = os.path.join(mudra_folder, img_file)
        img = cv2.imread(img_path)
        img = cv2.resize(img, (224, 224))
        
        contour = get_contour_features(img)
        lm = get_landmark_features(img)
        features = np.concatenate([contour, lm])
        
        X.append(features)
        y.append(label_idx)

X = np.array(X)
y = np.array(y)

# --- Train Random Forest ---
clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X, y)

# --- Save model + classes together ---
os.makedirs("models", exist_ok=True)
joblib.dump({
    "model": clf,
    "classes": mudra_classes
}, "models/hmra_rf.joblib")
print("✅ Model saved as hmra_rf.joblib")

# --- Save mudra meanings (class names as keys) ---
mudra_meanings = {mudra_classes[i]: f"{mudra_classes[i]} meaning" for i in range(len(mudra_classes))}
with open("models/mudra_meanings.json", "w") as f:
    json.dump(mudra_meanings, f, indent=4)
print("✅ Mudra meanings saved")
