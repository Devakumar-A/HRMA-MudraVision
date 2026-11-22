import numpy as np

_hands = None
_mp_available = None

def _get_hands_detector():
    """
    Lazily initialize MediaPipe Hands detector.
    If mediapipe is not installed, gracefully returns None.
    """
    global _hands, _mp_available
    if _mp_available is False:
        return None
    if _hands is not None:
        return _hands
    try:
        import mediapipe as mp
        mp_hands = mp.solutions.hands
        _hands = mp_hands.Hands(static_image_mode=True, max_num_hands=1)
        _mp_available = True
        return _hands
    except Exception as e:
        _mp_available = False
        print(f"⚠️ MediaPipe not available: {e}. Falling back to zero-filled landmark features.")
        return None

def get_contour_features(image):
    """
    Extract 7 Hu Moments from image contour.
    Returns 7-dimensional numpy array (log-transformed).
    """
    if image is None:
        return np.zeros(7)
    
    try:
        import cv2
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
            
        _, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if len(contours) == 0:
            return np.zeros(7)

        largest_contour = max(contours, key=cv2.contourArea)
        hu_moments = cv2.HuMoments(cv2.moments(largest_contour)).flatten()
        hu_moments = -np.sign(hu_moments) * np.log10(np.abs(hu_moments) + 1e-10)
        return hu_moments
    except Exception as e:
        print(f"⚠️ Error computing contour features: {e}")
        return np.zeros(7)

def get_landmark_features(image):
    """
    Extract 21 3D hand landmarks using MediaPipe.
    Returns 63-dimensional numpy array (x, y, z for 21 joints).
    """
    if image is None:
        return np.zeros(21 * 3)
        
    detector = _get_hands_detector()
    if detector is None:
        return np.zeros(21 * 3)
        
    try:
        import cv2
        if len(image.shape) == 3:
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            image_rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            
        result = detector.process(image_rgb)
        
        if not result or not result.multi_hand_landmarks:
            return np.zeros(21 * 3)
        
        hand_landmarks = result.multi_hand_landmarks[0]
        coords = []
        for lm in hand_landmarks.landmark:
            coords.extend([lm.x, lm.y, lm.z])
        return np.array(coords)
    except Exception as e:
        print(f"⚠️ Error extracting landmarks: {e}")
        return np.zeros(21 * 3)
