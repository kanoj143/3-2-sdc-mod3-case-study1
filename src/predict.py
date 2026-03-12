"""
Prediction script for single image inference.
"""

import numpy as np
import cv2
from PIL import Image
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.model import DigitClassifier
from config import *

class Predictor:
    """Class for making predictions on new images."""
    
    def __init__(self, model_path=FINAL_MODEL_PATH):
        """Initialize predictor with trained model."""
        
        self.model_path = model_path
        self.classifier = DigitClassifier()
        
        if os.path.exists(model_path):
            self.classifier.load_model(model_path)
        else:
            print(f"Warning: Model not found at {model_path}")
            self.classifier = None
    
    def preprocess_image(self, image_path):
        """
        Preprocess a single image for prediction.
        
        Args:
            image_path: Path to the image file
            
        Returns:
            Preprocessed image array
        """
        # Read image
        if image_path.endswith('.npy'):
            image = np.load(image_path)
        else:
            # Read with OpenCV
            image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
            
            if image is None:
                # Try with PIL
                image = Image.open(image_path).convert('L')
                image = np.array(image)
        
        # Resize to 28x28 if needed
        if image.shape != (28, 28):
            image = cv2.resize(image, (28, 28))
        
        # Normalize
        image = image.astype('float32') / 255.0
        
        # Flatten
        image = image.reshape(1, -1)
        
        return image
    
    def predict_single(self, image_path):
        """
        Predict digit from a single image.
        
        Args:
            image_path: Path to the image file
            
        Returns:
            Predicted digit and confidence
        """
        if self.classifier is None:
            print("Error: No model loaded!")
            return None, None
        
        # Preprocess image
        processed_image = self.preprocess_image(image_path)
        
        # Make prediction
        predictions, predicted_class = self.classifier.predict(processed_image)
        
        # Get confidence
        confidence = np.max(predictions[0])
        
        return predicted_class[0], confidence
    
    def predict_batch(self, image_paths):
        """
        Predict digits from multiple images.
        
        Args:
            image_paths: List of image paths
            
        Returns:
            List of (predicted_digit, confidence) tuples
        """
        results = []
        
        for image_path in image_paths:
            digit, confidence = self.predict_single(image_path)
            results.append((digit, confidence, image_path))
        
        return results

def main():
    """Main prediction function."""
    
    print("\n" + "="*60)
    print("HANDWRITTEN DIGIT RECOGNITION - PREDICTION")
    print("="*60)
    
    # Get image path from user
    if len(sys.argv) > 1:
        image_path = sys.argv[1]
    else:
        image_path = input("Enter path to image file: ")
    
    # Check if file exists
    if not os.path.exists(image_path):
        print(f"Error: File not found at {image_path}")
        return
    
    # Create predictor
    predictor = Predictor()
    
    # Make prediction
    print(f"\nPredicting digit from: {image_path}")
    digit, confidence = predictor.predict_single(image_path)
    
    if digit is not None:
        print("\n" + "="*40)
        print(f"PREDICTED DIGIT: {digit}")
        print(f"CONFIDENCE: {confidence:.4f} ({confidence*100:.2f}%)")
        print("="*40)
        
        # Show top 3 predictions
        processed_image = predictor.preprocess_image(image_path)
        predictions, _ = predictor.classifier.predict(processed_image)
        top_3_indices = np.argsort(predictions[0])[-3:][::-1]
        
        print("\nTop 3 predictions:")
        for idx in top_3_indices:
            print(f"  Digit {idx}: {predictions[0][idx]:.4f}")
    else:
        print("Prediction failed!")

if __name__ == "__main__":
    main()