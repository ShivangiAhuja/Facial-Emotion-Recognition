import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
from skimage.feature import hog, local_binary_pattern
import os
import pickle

class FacialEmotionRecognition:
    def __init__(self):
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        self.scaler = StandardScaler()
        self.svm_model = None
        self.ann_model = None
        self.emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
        
    def detect_face(self, image):
        """Detect face in the image"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, 1.3, 5)
        
        if len(faces) > 0:
            (x, y, w, h) = faces[0]
            face_roi = gray[y:y+h, x:x+w]
            face_roi = cv2.resize(face_roi, (48, 48))
            return face_roi, (x, y, w, h)
        return None, None
    
    def extract_hog_features(self, image):
        """Extract HOG (Histogram of Oriented Gradients) features"""
        features, hog_image = hog(
            image,
            orientations=9,
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2),
            visualize=True,
            block_norm='L2-Hys'
        )
        return features
    
    def extract_lbp_features(self, image):
        """Extract LBP (Local Binary Pattern) features"""
        radius = 3
        n_points = 8 * radius
        lbp = local_binary_pattern(image, n_points, radius, method='uniform')
        
        # Calculate histogram with fixed number of bins
        n_bins = n_points + 2  # Fixed size for uniform LBP
        hist, _ = np.histogram(lbp, bins=n_bins, range=(0, n_bins), density=True)
        return hist
    
    def extract_pixel_features(self, image):
        """Extract raw pixel intensity features"""
        # Flatten and normalize
        return image.flatten() / 255.0
    
    def extract_combined_features(self, image):
        """Combine multiple feature extraction techniques"""
        hog_features = self.extract_hog_features(image)
        lbp_features = self.extract_lbp_features(image)
        pixel_features = self.extract_pixel_features(image)
        
        # Reduce pixel features by taking every 4th pixel to manage size
        pixel_features_reduced = pixel_features[::4]
        
        # Combine all features
        combined = np.concatenate([hog_features, lbp_features, pixel_features_reduced])
        return combined
    
    def prepare_dataset(self, data_dir, feature_type='combined'):
        """
        Prepare dataset from directory structure:
        data_dir/
            Angry/
            Happy/
            Sad/
            ...
        """
        X = []
        y = []
        expected_feature_size = None
        
        for idx, emotion in enumerate(self.emotion_labels):
            emotion_dir = os.path.join(data_dir, emotion)
            if not os.path.exists(emotion_dir):
                continue
                
            print(f"Processing {emotion}...")
            image_files = [f for f in os.listdir(emotion_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            
            for img_name in image_files:
                try:
                    img_path = os.path.join(emotion_dir, img_name)
                    image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                    
                    if image is not None:
                        # Ensure consistent size
                        image = cv2.resize(image, (48, 48))
                        
                        # Extract features based on type
                        if feature_type == 'hog':
                            features = self.extract_hog_features(image)
                        elif feature_type == 'lbp':
                            features = self.extract_lbp_features(image)
                        elif feature_type == 'pixel':
                            features = self.extract_pixel_features(image)
                        else:  # combined
                            features = self.extract_combined_features(image)
                        
                        # Ensure features is 1D array
                        features = np.array(features).flatten().astype(np.float32)
                        
                        # Check feature size consistency
                        if expected_feature_size is None:
                            expected_feature_size = len(features)
                            print(f"Feature vector size: {expected_feature_size}")
                        
                        if len(features) == expected_feature_size:
                            X.append(features)
                            y.append(idx)
                        else:
                            print(f"Skipping {img_name}: inconsistent feature size {len(features)} vs {expected_feature_size}")
                            
                except Exception as e:
                    print(f"Error processing {img_name}: {e}")
                    continue
        
        # Convert to numpy arrays
        X = np.vstack(X)  # Stack arrays vertically
        y = np.array(y, dtype=np.int32)
        
        print(f"\nDataset prepared: {len(X)} samples")
        print(f"Feature shape: {X.shape}")
        
        return X, y
    
    def train_svm(self, X_train, y_train, kernel='rbf'):
        """Train SVM classifier"""
        print("\nTraining SVM model...")
        self.svm_model = SVC(kernel=kernel, C=1.0, gamma='scale', probability=True)
        self.svm_model.fit(X_train, y_train)
        print("SVM training completed!")
    
    def train_ann(self, X_train, y_train, hidden_layers=(100, 50)):
        """Train Artificial Neural Network classifier"""
        print("\nTraining ANN model...")
        self.ann_model = MLPClassifier(
            hidden_layer_sizes=hidden_layers,
            activation='relu',
            solver='adam',
            max_iter=500,
            random_state=42
        )
        self.ann_model.fit(X_train, y_train)
        print("ANN training completed!")
    
    def evaluate_model(self, model, X_test, y_test, model_name):
        """Evaluate model performance"""
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        print(f"\n{model_name} Results:")
        print(f"Accuracy: {accuracy:.4f}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=self.emotion_labels, zero_division=0))
        
        # Confusion Matrix
        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=self.emotion_labels, 
                    yticklabels=self.emotion_labels)
        plt.title(f'{model_name} Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig(f'{model_name}_confusion_matrix.png')
        plt.show()
        
        return accuracy
    
    def predict_emotion(self, image, model_type='svm'):
        """Predict emotion from image"""
        face_roi, coords = self.detect_face(image)
        
        if face_roi is None:
            return None, None, None
        
        features = self.extract_combined_features(face_roi)
        features_scaled = self.scaler.transform([features])
        
        model = self.svm_model if model_type == 'svm' else self.ann_model
        prediction = model.predict(features_scaled)[0]
        probabilities = model.predict_proba(features_scaled)[0]
        
        return self.emotion_labels[prediction], probabilities, coords
    
    def process_video(self, video_path=0, model_type='svm'):
        """Process video stream for real-time emotion detection"""
        cap = cv2.VideoCapture(video_path)
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            emotion, probs, coords = self.predict_emotion(frame, model_type)
            
            if emotion:
                x, y, w, h = coords
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                
                # Display emotion and confidence
                confidence = max(probs) * 100
                text = f"{emotion}: {confidence:.1f}%"
                cv2.putText(frame, text, (x, y-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            
            cv2.imshow('Emotion Recognition', frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
    
    def save_models(self, path='models/'):
        """Save trained models"""
        os.makedirs(path, exist_ok=True)
        
        if self.svm_model:
            with open(os.path.join(path, 'svm_model.pkl'), 'wb') as f:
                pickle.dump(self.svm_model, f)
        
        if self.ann_model:
            with open(os.path.join(path, 'ann_model.pkl'), 'wb') as f:
                pickle.dump(self.ann_model, f)
        
        with open(os.path.join(path, 'scaler.pkl'), 'wb') as f:
            pickle.dump(self.scaler, f)
        
        print(f"Models saved to {path}")
    
    def load_models(self, path='models/'):
        """Load trained models"""
        with open(os.path.join(path, 'svm_model.pkl'), 'rb') as f:
            self.svm_model = pickle.load(f)
        
        with open(os.path.join(path, 'ann_model.pkl'), 'rb') as f:
            self.ann_model = pickle.load(f)
        
        with open(os.path.join(path, 'scaler.pkl'), 'rb') as f:
            self.scaler = pickle.load(f)
        
        print(f"Models loaded from {path}")


# Example usage
if __name__ == "__main__":
    fer = FacialEmotionRecognition()
    data_dir = "data"  # your dataset path

    # Check if features already exist (saves LOTS of time)
    if os.path.exists("features_X.npy") and os.path.exists("labels_y.npy"):
        print("✅ Loading preprocessed features...")
        X = np.load("features_X.npy")
        y = np.load("labels_y.npy")
    else:
        print("🧠 Extracting features from dataset (first time only)...")
        X, y = fer.prepare_dataset(data_dir, feature_type='combined')
        np.save("features_X.npy", X)
        np.save("labels_y.npy", y)

    # Split + scale
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    X_train_scaled = fer.scaler.fit_transform(X_train)
    X_test_scaled = fer.scaler.transform(X_test)

    # Flags to control training
    train_svm = True
    train_ann = False  # set to True only if you want to train ANN

    if train_svm:
        fer.train_svm(X_train_scaled, y_train)
        fer.evaluate_model(fer.svm_model, X_test_scaled, y_test, "SVM")

    if train_ann:
        fer.train_ann(X_train_scaled, y_train)
        fer.evaluate_model(fer.ann_model, X_test_scaled, y_test, "ANN")

    fer.save_models()

    # Later runs: just load models and test in real-time
    fer.load_models()
    fer.process_video(0, model_type='svm')
