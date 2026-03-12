"""
Training script for the handwritten digit recognition model.
"""

import numpy as np
import tensorflow as tf
import sys
import os
import warnings

# Suppress warnings
warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from src.data_loader import DataLoader
    from src.model import DigitClassifier
    from utils.visualization import Visualizer
    from config import *
except ImportError as e:
    print(f"Error importing modules: {e}")
    print("Please make sure you're running from the project root directory.")
    sys.exit(1)

def check_tensorflow_version():
    """Check TensorFlow version and print compatibility info."""
    print(f"TensorFlow version: {tf.__version__}")
    print(f"Keras version: {tf.keras.__version__}")
    
    if tf.__version__ < '2.0.0':
        print("Warning: TensorFlow version is below 2.0.0. Some features may not work.")
    elif tf.__version__ >= '2.13.0':
        print("Note: You're using TensorFlow 2.13+. If you encounter issues, consider downgrading to 2.12.0")

def set_seed(seed=42):
    """Set random seeds for reproducibility."""
    np.random.seed(seed)
    tf.random.set_seed(seed)
    print(f"Random seed set to {seed}")

def main():
    """Main training function."""
    
    print("\n" + "="*60)
    print("HANDWRITTEN DIGIT RECOGNITION - TRAINING")
    print("="*60)
    
    # Check TensorFlow version
    check_tensorflow_version()
    
    # Set random seed
    set_seed()
    
    try:
        # Step 1: Load and preprocess data
        print("\n[Step 1] Loading and preprocessing data...")
        data_loader = DataLoader()
        data_loader.get_data_summary()
        (x_train, y_train), (x_val, y_val), (x_test, y_test) = data_loader.load_data()
        
        # Step 2: Build and compile model
        print("\n[Step 2] Building neural network model...")
        classifier = DigitClassifier()
        classifier.build_model()
        classifier.compile_model(learning_rate=LEARNING_RATE)
        
        # Step 3: Train model
        print("\n[Step 3] Training model...")
        print(f"Training for {EPOCHS} epochs with batch size {BATCH_SIZE}")
        print(f"Training samples: {len(x_train)}, Validation samples: {len(x_val)}")
        
        history = classifier.train(
            x_train, y_train,
            x_val, y_val,
            epochs=EPOCHS,
            batch_size=BATCH_SIZE
        )
        
        # Step 4: Evaluate model
        print("\n[Step 4] Evaluating model on test data...")
        test_loss, test_accuracy = classifier.evaluate(x_test, y_test)
        
        # Step 5: Visualize results
        print("\n[Step 5] Visualizing results...")
        visualizer = Visualizer()
        
        # Plot training history
        if PLOT_TRAINING_HISTORY and history is not None:
            visualizer.plot_training_history(history)
        
        # Plot confusion matrix
        if PLOT_CONFUSION_MATRIX:
            _, y_pred_classes = classifier.predict(x_test)
            y_true_classes = np.argmax(y_test, axis=1)
            visualizer.plot_confusion_matrix(y_true_classes, y_pred_classes)
        
        # Plot sample predictions
        if PLOT_SAMPLE_PREDICTIONS:
            # Reshape for visualization if flattened
            if len(x_test.shape) == 2 and x_test.shape[1] == 784:
                x_test_images = x_test.reshape(-1, 28, 28)
            else:
                x_test_images = x_test
            
            y_true_classes = np.argmax(y_test, axis=1)
            _, y_pred_classes = classifier.predict(x_test)
            visualizer.plot_sample_predictions(
                x_test_images, 
                y_true_classes, 
                y_pred_classes
            )
        
        # Step 6: Save model
        print("\n[Step 6] Saving model...")
        classifier.save_model(FINAL_MODEL_PATH)
        
        # Print final summary
        print("\n" + "="*60)
        print("TRAINING COMPLETED SUCCESSFULLY!")
        print(f"Final Test Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
        print(f"Final Test Loss: {test_loss:.4f}")
        print("="*60)
        
        return test_accuracy
        
    except Exception as e:
        print(f"\n❌ Error during training: {e}")
        import traceback
        traceback.print_exc()
        return None

if __name__ == "__main__":
    main()