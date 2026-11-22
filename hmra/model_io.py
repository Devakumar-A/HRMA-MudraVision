import os
import json
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

def create_default_model(model_path="models/hmra_rf.joblib", meanings_path="models/mudra_meanings.json"):
    """
    Creates and saves a default placeholder model and meanings if none exist.
    """
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    mudra_classes = {
        0: "Pathaka",
        1: "Tripathaka",
        2: "Ardhapathaka",
        3: "Mayura",
        4: "Alapadmam"
    }
    dummy_meanings = {
        "Pathaka": "Flag - signifies clouds, forest, open sea, blessing",
        "Tripathaka": "Three parts of a flag - signifies crown, tree, arrow, thunder",
        "Ardhapathaka": "Half flag - signifies knife, bridge, banner",
        "Mayura": "Peacock - signifies peacock, creeper, bird",
        "Alapadmam": "Full-bloomed lotus - signifies beauty, flower, fruit"
    }
    X_dummy = np.random.rand(10, 70)
    y_dummy = np.array([0, 1, 2, 3, 4, 0, 1, 2, 3, 4])
    clf = RandomForestClassifier(n_estimators=10, random_state=42)
    clf.fit(X_dummy, y_dummy)

    joblib.dump({"model": clf, "classes": mudra_classes}, model_path)
    with open(meanings_path, "w", encoding="utf-8") as f:
        json.dump(dummy_meanings, f, indent=4)
    return clf, mudra_classes, dummy_meanings

def load_model(model_path="models/hmra_rf.joblib"):
    """
    Load trained model and classes dictionary.
    Handles dict format, raw classifier, and creates default if file does not exist.
    """
    if not os.path.exists(model_path):
        clf, classes, _ = create_default_model(model_path=model_path)
        return clf, classes

    data = joblib.load(model_path)
    if isinstance(data, dict) and "model" in data:
        clf = data["model"]
        raw_classes = data.get("classes", {})
        if isinstance(raw_classes, dict):
            classes = {int(k) if str(k).isdigit() else k: v for k, v in raw_classes.items()}
        else:
            classes = {i: str(c) for i, c in enumerate(raw_classes)}
        return clf, classes
    else:
        clf = data
        classes = {i: f"Mudra_{c}" for i, c in enumerate(getattr(clf, "classes_", range(5)))}
        return clf, classes

def load_meanings(meanings_path="models/mudra_meanings.json"):
    """
    Load mudra meanings dictionary.
    """
    if not os.path.exists(meanings_path):
        if os.path.exists("models/hmra_rf.joblib"):
            return {}
        _, _, meanings = create_default_model(meanings_path=meanings_path)
        return meanings
    with open(meanings_path, "r", encoding="utf-8") as f:
        return json.load(f)
