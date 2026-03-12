"""
Main entry point for the Handwritten Digit Recognition project.
Provides a command-line interface for training, evaluation, and prediction.
"""

import argparse
import sys
import os
import tensorflow as tf
import numpy as np

# Suppress TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

def setup_environment():
    """Setup environment and print system information."""
    print("\n" + "="*60)
    print("HANDWRITTEN DIGIT RECOGNITION SYSTEM")
    print("="*60)
    print(f"Python version: {sys.version}")
    print(f"TensorFlow version: {tf.__version__}")
    print(f"NumPy version: {np.__version__}")
    print("="*60 + "\n")

def train_mode():
    """Execute training mode."""
    try:
        from src.train import main as train_main
        train_main()
    except ImportError as e:
        print(f"Error importing training module: {e}")
        print("Make sure you're running from the project root directory.")
        sys.exit(1)
    except Exception as e:
        print(f"Error during training: {e}")
        sys.exit(1)

def evaluate_mode():
    """Execute evaluation mode."""
    try:
        from src.evaluate import evaluate_model
        evaluate_model()
    except ImportError as e:
        print(f"Error importing evaluation module: {e}")
        sys.exit(1)
    except FileNotFoundError:
        print("Error: Trained model not found. Please train the model first using:")
        print("  python main.py --mode train")
        sys.exit(1)
    except Exception as e:
        print(f"Error during evaluation: {e}")
        sys.exit(1)

def predict_mode(image_path):
    """Execute prediction mode for a single image."""
    try:
        from src.predict import main as predict_main
        # Pass the image path as command line argument
        sys.argv = [sys.argv[0], image_path]
        predict_main()
    except ImportError as e:
        print(f"Error importing prediction module: {e}")
        sys.exit(1)
    except FileNotFoundError:
        print("Error: Trained model not found. Please train the model first using:")
        print("  python main.py --mode train")
        sys.exit(1)
    except Exception as e:
        print(f"Error during prediction: {e}")
        sys.exit(1)

def explore_mode():
    """Launch Jupyter notebook for exploration."""
    try:
        import subprocess
        import webbrowser
        from time import sleep
        
        print("Launching Jupyter Notebook for exploration...")
        print("Notebook location: notebooks/exploration.ipynb")
        print("\n" + "-"*40)
        print("Instructions:")
        print("1. A Jupyter notebook server will start")
        print("2. Your browser will open automatically")
        print("3. Navigate to 'exploration.ipynb' in the file browser")
        print("4. Run all cells to explore the data")
        print("-"*40 + "\n")
        
        # Start Jupyter notebook server
        process = subprocess.Popen(
            ['jupyter', 'notebook', 'notebooks/exploration.ipynb'],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE
        )
        
        # Wait for server to start
        sleep(3)
        
        # Open browser
        webbrowser.open('http://localhost:8888')
        
        print("Press Ctrl+C to stop the server when done.\n")
        process.wait()
        
    except ImportError:
        print("Error: Jupyter not installed. Install with: pip install jupyter")
        sys.exit(1)
    except FileNotFoundError:
        print("Error: exploration.ipynb not found in notebooks directory.")
        print("Creating a new notebook...")
        
        # Create notebooks directory if it doesn't exist
        os.makedirs('notebooks', exist_ok=True)
        
        # Create a simple notebook
        create_sample_notebook()
        
        # Try again
        explore_mode()
    except Exception as e:
        print(f"Error launching notebook: {e}")
        sys.exit(1)

def create_sample_notebook():
    """Create a sample notebook if it doesn't exist."""
    notebook_content = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# Handwritten Digit Recognition - Exploratory Data Analysis\n",
                    "\n",
                    "This notebook explores the MNIST dataset and demonstrates the handwritten digit recognition pipeline."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "source": [
                    "# Import necessary libraries\n",
                    "import numpy as np\n",
                    "import matplotlib.pyplot as plt\n",
                    "import seaborn as sns\n",
                    "import tensorflow as tf\n",
                    "from tensorflow.keras.datasets import mnist\n",
                    "import sys\n",
                    "import os\n",
                    "\n",
                    "# Add project root to path\n",
                    "sys.path.append(os.path.abspath('..'))\n",
                    "\n",
                    "# Import project modules\n",
                    "from src.data_loader import DataLoader\n",
                    "from src.model import DigitClassifier\n",
                    "from utils.visualization import Visualizer\n",
                    "from config import *\n",
                    "\n",
                    "# Set style\n",
                    "plt.style.use('seaborn-v0_8-darkgrid')\n",
                    "sns.set_palette(\"husl\")"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## Load and Explore Data"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "source": [
                    "# Load raw data\n",
                    "(x_train_raw, y_train_raw), (x_test_raw, y_test_raw) = mnist.load_data()\n",
                    "\n",
                    "print(f\"Training data shape: {x_train_raw.shape}\")\n",
                    "print(f\"Training labels shape: {y_train_raw.shape}\")\n",
                    "print(f\"Test data shape: {x_test_raw.shape}\")\n",
                    "print(f\"Test labels shape: {y_test_raw.shape}\")\n",
                    "\n",
                    "print(f\"\\nPixel value range: [{x_train_raw.min()}, {x_train_raw.max()}]\")\n",
                    "print(f\"Data type: {x_train_raw.dtype}\")"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "source": [
                    "# Visualize sample images\n",
                    "fig, axes = plt.subplots(2, 5, figsize=(15, 6))\n",
                    "axes = axes.ravel()\n",
                    "\n",
                    "for i in range(10):\n",
                    "    idx = np.where(y_train_raw == i)[0][0]\n",
                    "    axes[i].imshow(x_train_raw[idx], cmap='gray')\n",
                    "    axes[i].set_title(f'Label: {i}', fontsize=12, fontweight='bold')\n",
                    "    axes[i].axis('off')\n",
                    "\n",
                    "plt.suptitle('Sample Images from MNIST Dataset', fontsize=16, fontweight='bold', y=1.02)\n",
                    "plt.tight_layout()\n",
                    "plt.show()"
                ]
            }
        ],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "codemirror_mode": {
                    "name": "ipython",
                    "version": 3
                },
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "nbconvert_exporter": "python",
                "pygments_lexer": "ipython3",
                "version": "3.9.0"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 4
    }
    
    import json
    with open('notebooks/exploration.ipynb', 'w') as f:
        json.dump(notebook_content, f, indent=2)
    
    print("Sample notebook created at notebooks/exploration.ipynb")

def batch_predict_mode(image_dir):
    """Execute batch prediction mode for multiple images in a directory."""
    try:
        from src.predict import Predictor
        import glob
        
        # Get all image files
        image_extensions = ['*.png', '*.jpg', '*.jpeg', '*.bmp', '*.gif', '*.npy']
        image_files = []
        
        for ext in image_extensions:
            image_files.extend(glob.glob(os.path.join(image_dir, ext)))
            image_files.extend(glob.glob(os.path.join(image_dir, ext.upper())))
        
        if not image_files:
            print(f"No image files found in {image_dir}")
            return
        
        print(f"Found {len(image_files)} images for prediction")
        
        # Initialize predictor
        predictor = Predictor()
        
        if predictor.classifier is None:
            print("Error: No trained model found!")
            return
        
        # Process each image
        results = []
        for image_path in image_files:
            print(f"\nProcessing: {os.path.basename(image_path)}")
            digit, confidence = predictor.predict_single(image_path)
            
            if digit is not None:
                results.append((image_path, digit, confidence))
                print(f"  Predicted: {digit} (Confidence: {confidence:.4f})")
            else:
                print(f"  Failed to process")
        
        # Save results to file
        if results:
            output_file = os.path.join(image_dir, 'prediction_results.txt')
            with open(output_file, 'w') as f:
                f.write("Handwritten Digit Recognition Results\n")
                f.write("="*50 + "\n\n")
                for image_path, digit, confidence in results:
                    f.write(f"File: {os.path.basename(image_path)}\n")
                    f.write(f"Predicted Digit: {digit}\n")
                    f.write(f"Confidence: {confidence:.4f} ({confidence*100:.2f}%)\n")
                    f.write("-"*30 + "\n")
            
            print(f"\nResults saved to: {output_file}")
    
    except ImportError as e:
        print(f"Error importing prediction module: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"Error during batch prediction: {e}")
        sys.exit(1)

def main():
    """Main function to handle command line arguments."""
    
    # Setup argument parser
    parser = argparse.ArgumentParser(
        description='Handwritten Digit Recognition using Neural Networks',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --mode train                    # Train the model
  python main.py --mode evaluate                  # Evaluate the model
  python main.py --mode predict --image_path test.png  # Predict single image
  python main.py --mode batch --image_dir ./test_images/  # Batch predict
  python main.py --mode explore                   # Launch exploration notebook
  python main.py --mode help                       # Show this help message
        """
    )
    
    parser.add_argument('--mode', type=str, default='train',
                        choices=['train', 'evaluate', 'predict', 'batch', 'explore', 'help'],
                        help='Mode to run: train, evaluate, predict, batch, explore, or help')
    
    parser.add_argument('--image_path', type=str, default=None,
                        help='Path to image file for prediction mode')
    
    parser.add_argument('--image_dir', type=str, default=None,
                        help='Directory containing images for batch prediction mode')
    
    # Parse arguments
    args = parser.parse_args()
    
    # Show help if requested
    if args.mode == 'help' or (len(sys.argv) == 1):
        parser.print_help()
        return
    
    # Setup environment
    setup_environment()
    
    # Execute requested mode
    if args.mode == 'train':
        print("🚀 Starting training mode...")
        train_mode()
    
    elif args.mode == 'evaluate':
        print("📊 Starting evaluation mode...")
        evaluate_mode()
    
    elif args.mode == 'predict':
        if args.image_path is None:
            print("❌ Error: --image_path required for prediction mode")
            print("Example: python main.py --mode predict --image_path test.png")
            sys.exit(1)
        
        if not os.path.exists(args.image_path):
            print(f"❌ Error: Image file not found: {args.image_path}")
            sys.exit(1)
        
        print(f"🔍 Starting prediction mode for: {args.image_path}")
        predict_mode(args.image_path)
    
    elif args.mode == 'batch':
        if args.image_dir is None:
            print("❌ Error: --image_dir required for batch prediction mode")
            print("Example: python main.py --mode batch --image_dir ./test_images/")
            sys.exit(1)
        
        if not os.path.exists(args.image_dir):
            print(f"❌ Error: Directory not found: {args.image_dir}")
            sys.exit(1)
        
        if not os.path.isdir(args.image_dir):
            print(f"❌ Error: Path is not a directory: {args.image_dir}")
            sys.exit(1)
        
        print(f"📁 Starting batch prediction mode for directory: {args.image_dir}")
        batch_predict_mode(args.image_dir)
    
    elif args.mode == 'explore':
        print("🔬 Starting exploration mode...")
        explore_mode()
    
    else:
        print(f"❌ Unknown mode: {args.mode}")
        parser.print_help()
        sys.exit(1)

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️  Process interrupted by user")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        sys.exit(1)