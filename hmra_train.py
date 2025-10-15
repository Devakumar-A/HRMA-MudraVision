import cv2
import os
import numpy as np

# Path to your dataset
dataset_path = "Dataset"

# Resize images to 224x224
IMG_SIZE = 224

def load_images(dataset_path):
    images = []
    labels = []

    # Each subfolder is a mudra
    mudras = os.listdir(dataset_path)
    for label_idx, mudra in enumerate(mudras):
        mudra_path = os.path.join(dataset_path, mudra)
        for img_file in os.listdir(mudra_path):
            img_path = os.path.join(mudra_path, img_file)
            img = cv2.imread(img_path)
            if img is not None:
                img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                images.append(img)
                labels.append(label_idx)
    
    return np.array(images), np.array(labels), mudras

images, labels, mudra_names = load_images(dataset_path)
print("Images loaded:", images.shape)
print("Number of mudras:", len(mudra_names))



def get_contour_features(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if len(contours) == 0:
        return np.zeros(7)  # 7 Hu Moments

    largest_contour = max(contours, key=cv2.contourArea)
    hu_moments = cv2.HuMoments(cv2.moments(largest_contour)).flatten()
    hu_moments = -np.sign(hu_moments) * np.log10(np.abs(hu_moments) + 1e-10)
    return hu_moments


import mediapipe as mp

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=True, max_num_hands=1)
mp_drawing = mp.solutions.drawing_utils

def get_landmark_features(image):
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    result = hands.process(image_rgb)
    
    if not result.multi_hand_landmarks:
        return np.zeros(21*3)  # 21 landmarks x 3 coordinates
    
    hand_landmarks = result.multi_hand_landmarks[0]
    coords = []
    for lm in hand_landmarks.landmark:
        coords.extend([lm.x, lm.y, lm.z])
    return np.array(coords)


feature_list = []
for img in images:
    contour_feat = get_contour_features(img)
    landmark_feat = get_landmark_features(img)
    combined_feat = np.concatenate([contour_feat, landmark_feat])
    feature_list.append(combined_feat)

X = np.array(feature_list)
y = labels
print("Feature vector shape:", X.shape)



from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train classifier
clf = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)

clf.fit(X_train, y_train)

# Predict
y_pred = clf.predict(X_test)

# Evaluation
from sklearn.utils.multiclass import unique_labels
from sklearn.metrics import classification_report, confusion_matrix

# Find the unique labels actually present in y_test
labels_present = unique_labels(y_test)

# Map only those labels to names
target_names_present = [mudra_names[i] for i in labels_present]

# Classification report using only present classes
print(classification_report(y_test, y_pred, labels=labels_present, target_names=target_names_present))

# Confusion matrix (optional)
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred, labels=labels_present))

