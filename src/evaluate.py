"""
Evaluation script for the trained model.
"""

import numpy as np
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data_loader import DataLoader
from src.model import DigitClassifier
from utils.visualization import Visualizer
from config import *

def evaluate_model():
    """Evaluate the trained model on test data."""
    
    print("\n" + "="*60)
    print("HANDWRITTEN DIGIT RECOGNITION - EVALUATION")
    print("="*60)
    
    # Load test data
    print("\nLoading test data...")
    data_loader = DataLoader()
    (_, _), (_, _), (x_test, y_test) = data_loader.load_data()
    
    # Load trained model
    print("\nLoading trained model...")
    classifier = DigitClassifier()
    
    if os.path.exists(FINAL_MODEL_PATH):
        classifier.load_model(FINAL_MODEL_PATH)
    elif os.path.exists(CHECKPOINT_PATH):
        classifier.load_model(CHECKPOINT_PATH)
    else:
        print("Error: No trained model found!")
        return
    
    # Detailed evaluation
    print("\nPerforming detailed evaluation...")
    
    # Overall accuracy
    test_loss, test_accuracy = classifier.evaluate(x_test, y_test)
    
    # Per-class accuracy
    predictions, predicted_classes = classifier.predict(x_test)
    true_classes = np.argmax(y_test, axis=1)
    
    # Calculate per-class accuracy
    print("\nPer-class Accuracy:")
    print("-" * 30)
    for digit in range(10):
        mask = (true_classes == digit)
        if np.sum(mask) > 0:
            class_accuracy = np.mean(predicted_classes[mask] == digit)
            print(f"Digit {digit}: {class_accuracy:.4f} ({np.sum(mask)} samples)")
    
    # Generate evaluation report
    print("\nGenerating evaluation report...")
    visualizer = Visualizer()
    visualizer.plot_confusion_matrix(true_classes, predicted_classes)
    
    print("\n" + "="*60)
    print("EVALUATION COMPLETED!")
    print("="*60)

if __name__ == "__main__":
    evaluate_model()