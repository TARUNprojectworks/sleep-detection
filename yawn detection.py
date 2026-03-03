import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from collections import deque

# ----------------------
# 1. Mouth Feature Extraction
# ----------------------
def extract_mouth_features(image):
    """
    Extract multiple features from mouth region for better yawn detection.
    Returns a feature vector: [mar, lip_distance, mouth_area_ratio, vertical_opening]
    """
    if image is None:
        return [0, 0, 0, 0]
    
    h, w = image.shape[:2]
    
    # For small cropped face images, use bottom 40% as mouth region
    mouth_roi = image[int(h*0.5):, :]
    
    # Convert to grayscale
    if len(mouth_roi.shape) == 3:
        gray = cv2.cvtColor(mouth_roi, cv2.COLOR_BGR2GRAY)
    else:
        gray = mouth_roi
    
    # Apply CLAHE for better contrast
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    gray = clahe.apply(gray)
    
    # Threshold to find dark regions (mouth opening)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    # Find contours
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    roi_h, roi_w = gray.shape
    
    if contours:
        # Find largest contour
        largest_contour = max(contours, key=cv2.contourArea)
        x, y, cw, ch = cv2.boundingRect(largest_contour)
        
        # Feature 1: MAR (aspect ratio)
        mar = ch / cw if cw > 0 else 0
        
        # Feature 2: Lip distance (vertical height normalized)
        lip_distance = ch / roi_h if roi_h > 0 else 0
        
        # Feature 3: Mouth area ratio
        mouth_area = cv2.contourArea(largest_contour)
        mouth_area_ratio = mouth_area / (roi_w * roi_h) if (roi_w * roi_h) > 0 else 0
        
        # Feature 4: Vertical opening (vertical profile)
        vertical_profile = np.sum(thresh, axis=1)
        if len(vertical_profile) > 0:
            middle_idx = len(vertical_profile) // 2
            vertical_opening = vertical_profile[middle_idx] / 255.0 if roi_w > 0 else 0
        else:
            vertical_opening = 0
            
        return [mar, lip_distance, mouth_area_ratio, vertical_opening]
    
    # Fallback: use vertical profile analysis
    vertical_profile = np.sum(thresh, axis=1)
    
    if len(vertical_profile) > 0:
        # Ratio of dark pixels in middle vs edges
        middle = vertical_profile[len(vertical_profile)//3:2*len(vertical_profile)//3]
        edges = np.concatenate([vertical_profile[:len(vertical_profile)//3], vertical_profile[2*len(vertical_profile)//3:]])
        
        mar = np.mean(middle) / (np.mean(edges) + 1)
        lip_distance = np.mean(middle) / 255.0
    else:
        mar = 0
        lip_distance = 0
    
    mouth_area_ratio = np.sum(thresh) / (255.0 * roi_w * roi_h) if (roi_w * roi_h) > 0 else 0
    vertical_opening = lip_distance
    
    return [mar, lip_distance, mouth_area_ratio, vertical_opening]


def compute_mar(image):
    """
    Compute Mouth Aspect Ratio (MAR) for yawn detection.
    Returns MAR value (higher = more mouth open = yawning)
    """
    features = extract_mouth_features(image)
    return features[0]  # Return MAR as primary feature


# ----------------------
# 2. Load dataset
# ----------------------
# Use relative path from current file location
current_dir = os.path.dirname(os.path.abspath(__file__))
dataset_path = os.path.join(current_dir, "archive")

print("Available folders:", os.listdir(dataset_path))

# Detect actual folder names (case-insensitive match)
available_folders = [f.lower() for f in os.listdir(dataset_path)]
folder_map = {}

geif "no yawn" in available_folders:
    folder_map[0] = [f for f in os.listdir(dataset_path) if f.lower() == "no yawn"][0]
elif "no_yawn" in available_folders:
    folder_map[0] = [f for f in os.listdir(dataset_path) if f.lower() == "no_yawn"][0]

if "yawn" in available_folders:
    folder_map[1] = [f for f in os.listdir(dataset_path) if f.lower() == "yawn"][0]

X, y = [], []

# Load dataset
print("Loading dataset...")
for label, folder in folder_map.items():
    folder_path = os.path.join(dataset_path, folder)
    print(f"Processing folder: {folder} ({label})")
    for img_name in os.listdir(folder_path):
        img_path = os.path.join(folder_path, img_name)
        img = cv2.imread(img_path)
        if img is not None:
            features = extract_mouth_features(img)
            X.append(features)
            y.append(label)

X = np.array(X)
y = np.array(y)
print("Dataset loaded:", X.shape, y.shape)
print(f"Class distribution - Yawn: {sum(y)}, No Yawn: {len(y) - sum(y)}")

# ----------------------
# 3. Train Random Forest
# ----------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Use class weights to handle imbalanced dataset
clf = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print("Image-based Accuracy:", accuracy)

# ----------------------
# 4. Prediction Functions
# ----------------------
def predict_image(img_path):
    """Predict yawn from a single image."""
    img = cv2.imread(img_path)
    if img is None:
        return 0
    features = extract_mouth_features(img)
    if sum(features) > 0:
        return int(clf.predict([features])[0])
    return 0  # default No Yawn


def predict_video(video_path, mar_threshold=0.5, sec_threshold=1.5):
    """
    Detect yawn in video using temporal analysis.
    """
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    mar_history = deque(maxlen=int(fps * 3))  # Keep last 3 seconds
    yawn_detected = 0
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            mar = compute_mar(frame)
            mar_history.append(mar)
            
            # Temporal MAR rule - check if mouth is open for sustained period
            if len(mar_history) >= int(fps * sec_threshold):
                recent_mars = list(mar_history)[-int(fps * sec_threshold):]
                if all(m > mar_threshold for m in recent_mars):
                    yawn_detected = 1
                    break
    finally:
        cap.release()
    
    return yawn_detected  # 0=No Yawn, 1=Yawn


# ----------------------
# 5. Example Usage
# ----------------------
# Test with one image from "yawn" folder (if exists)
if 1 in folder_map:
    test_img_path = os.path.join(dataset_path, folder_map[1], os.listdir(os.path.join(dataset_path, folder_map[1]))[0])
    img_result = predict_image(test_img_path)
    print("Image Prediction:", "Yawn" if img_result == 1 else "No Yawn")

