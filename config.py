"""
Configuration file for the Handwritten Digit Recognition project.
Contains all hyperparameters and configuration settings.
"""

import os

# Path configurations
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
MODEL_DIR = os.path.join(BASE_DIR, 'models')
NOTEBOOKS_DIR = os.path.join(BASE_DIR, 'notebooks')

# Create directories if they don't exist
for directory in [DATA_DIR, MODEL_DIR, NOTEBOOKS_DIR]:
    os.makedirs(directory, exist_ok=True)

# Model hyperparameters
INPUT_SIZE = 784  # 28x28 pixels flattened
HIDDEN_LAYER_1_SIZE = 128
HIDDEN_LAYER_2_SIZE = 64
OUTPUT_SIZE = 10  # 10 digits (0-9)

# Training hyperparameters
BATCH_SIZE = 32
EPOCHS = 20
LEARNING_RATE = 0.001
VALIDATION_SPLIT = 0.2
TEST_SIZE = 0.1
RANDOM_STATE = 42

# Early stopping
EARLY_STOPPING_PATIENCE = 5
EARLY_STOPPING_MIN_DELTA = 0.001

# Model checkpoint
CHECKPOINT_PATH = os.path.join(MODEL_DIR, 'best_model.h5')
FINAL_MODEL_PATH = os.path.join(MODEL_DIR, 'final_model.h5')

# Data preprocessing
NORMALIZE = True
FLATTEN_IMAGES = True
ONE_HOT_ENCODE = True

# Visualization
PLOT_TRAINING_HISTORY = True
PLOT_CONFUSION_MATRIX = True
PLOT_SAMPLE_PREDICTIONS = True

# Random seed for reproducibility
SEED = 42