# create_models_folder.py
import os
import json
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

# 1. Create the folder if it doesn't exist
os.makedirs("models", exist_ok=True)

# 2. Create a placeholder RandomForest model
# 70 features (7 contour + 63 landmarks)
X_dummy = np.random.rand(10, 70)
y_dummy = np.array([0, 1, 2, 3, 4, 0, 1, 2, 3, 4])
mudra_classes = {
    0: "Pathaka",
    1: "Tripathaka",
    2: "Ardhapathaka",
    3: "Mayura",
    4: "Alapadmam"
}

dummy_clf = RandomForestClassifier(n_estimators=10, random_state=42)
dummy_clf.fit(X_dummy, y_dummy)
joblib.dump({"model": dummy_clf, "classes": mudra_classes}, "models/hmra_rf.joblib")
print("✅ Dummy model saved to models/hmra_rf.joblib")

# 3. Create a placeholder mudra_meanings.json
dummy_meanings = {
    "Pathaka": "Flag - signifies clouds, forest, open sea, blessing",
    "Tripathaka": "Three parts of a flag - signifies crown, tree, arrow, thunder",
    "Ardhapathaka": "Half flag - signifies knife, bridge, banner",
    "Mayura": "Peacock - signifies peacock, creeper, bird",
    "Alapadmam": "Full-bloomed lotus - signifies beauty, flower, fruit"
}
with open("models/mudra_meanings.json", "w", encoding="utf-8") as f:
    json.dump(dummy_meanings, f, indent=4)
print("✅ Dummy meanings saved to models/mudra_meanings.json")
