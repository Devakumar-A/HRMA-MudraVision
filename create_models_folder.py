# create_models_folder.py
import os
import json
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

# 1. Create the folder if it doesn't exist
os.makedirs("models", exist_ok=True)

# 2. Create a placeholder RandomForest model
# This is just a dummy model to avoid errors; replace it with your trained model later
X_dummy = np.random.rand(5, 70)  # 70 features (7 contour + 63 landmarks)
y_dummy = np.array([0, 1, 2, 3, 4])  # 5 dummy classes
dummy_clf = RandomForestClassifier()
dummy_clf.fit(X_dummy, y_dummy)
joblib.dump(dummy_clf, "models/hmra_rf.joblib")
print("✅ Dummy model saved to models/hmra_rf.joblib")

# 3. Create a placeholder mudra_meanings.json
dummy_meanings = {
    "0": "Mudra 0 meaning",
    "1": "Mudra 1 meaning",
    "2": "Mudra 2 meaning",
    "3": "Mudra 3 meaning",
    "4": "Mudra 4 meaning"
}
with open("models/mudra_meanings.json", "w") as f:
    json.dump(dummy_meanings, f, indent=4)
print("✅ Dummy meanings saved to models/mudra_meanings.json")
