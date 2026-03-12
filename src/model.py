"""
Neural network model definition for handwritten digit recognition.
"""

import tensorflow as tf
from tensorflow.keras import layers, models
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import *

class DigitClassifier:
    """Neural network model for handwritten digit classification."""
    
    def __init__(self, input_size=INPUT_SIZE, hidden_size1=HIDDEN_LAYER_1_SIZE, 
                 hidden_size2=HIDDEN_LAYER_2_SIZE, output_size=OUTPUT_SIZE):
        """
        Initialize the DigitClassifier model.
        
        Args:
            input_size: Size of input layer (flattened image)
            hidden_size1: Size of first hidden layer
            hidden_size2: Size of second hidden layer
            output_size: Size of output layer (number of classes)
        """
        self.input_size = input_size
        self.hidden_size1 = hidden_size1
        self.hidden_size2 = hidden_size2
        self.output_size = output_size
        self.model = None
        self.history = None
        
    def build_model(self):
        """Build the neural network architecture."""
        
        model = models.Sequential([
            # Input layer
            layers.Input(shape=(self.input_size,)),
            
            # First hidden layer with dropout for regularization
            layers.Dense(self.hidden_size1, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            
            # Second hidden layer
            layers.Dense(self.hidden_size2, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            
            # Output layer with softmax activation
            layers.Dense(self.output_size, activation='softmax')
        ])
        
        self.model = model
        print("Model architecture built successfully!")
        self.model.summary()
        return self.model
    
    def compile_model(self, learning_rate=LEARNING_RATE):
        """Compile the model with optimizer, loss function, and metrics."""
        
        optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
        
        self.model.compile(
            optimizer=optimizer,
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        print("Model compiled successfully!")
        
    def get_callbacks(self):
        """Get training callbacks."""
        
        callbacks = [
            # Early stopping to prevent overfitting
            tf.keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=EARLY_STOPPING_PATIENCE,
                min_delta=EARLY_STOPPING_MIN_DELTA,
                restore_best_weights=True,
                verbose=1
            ),
            
            # Model checkpoint to save best model
            tf.keras.callbacks.ModelCheckpoint(
                filepath=CHECKPOINT_PATH,
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1
            ),
            
            # Reduce learning rate when plateau
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=3,
                min_lr=1e-6,
                verbose=1
            )
        ]
        
        return callbacks
    
    def train(self, x_train, y_train, x_val, y_val, epochs=EPOCHS, batch_size=BATCH_SIZE):
        """Train the model."""
        
        callbacks = self.get_callbacks()
        
        self.history = self.model.fit(
            x_train, y_train,
            batch_size=batch_size,
            epochs=epochs,
            validation_data=(x_val, y_val),
            callbacks=callbacks,
            verbose=1
        )
        
        print("Training completed!")
        return self.history
    
    def evaluate(self, x_test, y_test):
        """Evaluate the model on test data."""
        
        test_loss, test_accuracy = self.model.evaluate(x_test, y_test, verbose=0)
        
        print(f"\nTest Loss: {test_loss:.4f}")
        print(f"Test Accuracy: {test_accuracy:.4f}")
        
        return test_loss, test_accuracy
    
    def predict(self, x):
        """Make predictions on new data."""
        
        predictions = self.model.predict(x)
        predicted_classes = np.argmax(predictions, axis=1)
        
        return predictions, predicted_classes
    
    def save_model(self, filepath=FINAL_MODEL_PATH):
        """Save the trained model."""
        
        self.model.save(filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath=CHECKPOINT_PATH):
        """Load a saved model."""
        
        self.model = tf.keras.models.load_model(filepath)
        print(f"Model loaded from {filepath}")