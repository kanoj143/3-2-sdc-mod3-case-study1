"""
Visualization utilities for the handwritten digit recognition project.
"""

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import *

class Visualizer:
    """Class for creating visualizations."""
    
    def __init__(self):
        """Initialize visualizer with style settings."""
        plt.style.use('seaborn-v0_8-darkgrid')
        sns.set_palette("husl")
    
    def plot_training_history(self, history):
        """
        Plot training and validation accuracy/loss.
        
        Args:
            history: Keras training history object
        """
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        # Plot accuracy
        axes[0].plot(history.history['accuracy'], label='Training Accuracy', linewidth=2)
        axes[0].plot(history.history['val_accuracy'], label='Validation Accuracy', linewidth=2)
        axes[0].set_title('Model Accuracy', fontsize=14, fontweight='bold')
        axes[0].set_xlabel('Epoch', fontsize=12)
        axes[0].set_ylabel('Accuracy', fontsize=12)
        axes[0].legend(fontsize=11)
        axes[0].grid(True, alpha=0.3)
        
        # Plot loss
        axes[1].plot(history.history['loss'], label='Training Loss', linewidth=2)
        axes[1].plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
        axes[1].set_title('Model Loss', fontsize=14, fontweight='bold')
        axes[1].set_xlabel('Epoch', fontsize=12)
        axes[1].set_ylabel('Loss', fontsize=12)
        axes[1].legend(fontsize=11)
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(MODEL_DIR, 'training_history.png'), dpi=300, bbox_inches='tight')
        plt.show()
        
        # Print final metrics
        print("\nFinal Training Metrics:")
        print(f"Training Accuracy: {history.history['accuracy'][-1]:.4f}")
        print(f"Validation Accuracy: {history.history['val_accuracy'][-1]:.4f}")
        print(f"Training Loss: {history.history['loss'][-1]:.4f}")
        print(f"Validation Loss: {history.history['val_loss'][-1]:.4f}")
    
    def plot_confusion_matrix(self, y_true, y_pred):
        """
        Plot confusion matrix.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
        """
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True,
                   xticklabels=range(10), yticklabels=range(10))
        plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
        plt.xlabel('Predicted Label', fontsize=14)
        plt.ylabel('True Label', fontsize=14)
        plt.tight_layout()
        plt.savefig(os.path.join(MODEL_DIR, 'confusion_matrix.png'), dpi=300, bbox_inches='tight')
        plt.show()
        
        # Print classification report
        print("\nClassification Report:")
        print("="*60)
        print(classification_report(y_true, y_pred, digits=4))
    
    def plot_sample_predictions(self, images, y_true, y_pred, num_samples=10):
        """
        Plot sample images with their predictions.
        
        Args:
            images: Array of images
            y_true: True labels
            y_pred: Predicted labels
            num_samples: Number of samples to plot
        """
        # Randomly select samples
        indices = np.random.choice(len(images), num_samples, replace=False)
        
        fig, axes = plt.subplots(2, 5, figsize=(15, 6))
        axes = axes.ravel()
        
        for i, idx in enumerate(indices):
            axes[i].imshow(images[idx], cmap='gray')
            
            # Color code based on correct/incorrect prediction
            if y_true[idx] == y_pred[idx]:
                color = 'green'
                title = f'True: {y_true[idx]}\nPred: {y_pred[idx]} ✓'
            else:
                color = 'red'
                title = f'True: {y_true[idx]}\nPred: {y_pred[idx]} ✗'
            
            axes[i].set_title(title, color=color, fontsize=11, fontweight='bold')
            axes[i].axis('off')
        
        plt.suptitle('Sample Predictions', fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig(os.path.join(MODEL_DIR, 'sample_predictions.png'), dpi=300, bbox_inches='tight')
        plt.show()
        
        # Calculate and print accuracy on shown samples
        correct = sum(y_true[idx] == y_pred[idx] for idx in indices)
        print(f"\nSample Accuracy: {correct}/{num_samples} = {correct/num_samples:.2%}")
    
    def plot_model_architecture(self, model):
        """
        Plot model architecture summary.
        
        Args:
            model: Keras model
        """
        # Get layer information
        layer_names = []
        layer_output_shapes = []
        layer_params = []
        
        for layer in model.layers:
            layer_names.append(layer.name)
            layer_output_shapes.append(str(layer.output_shape))
            layer_params.append(layer.count_params())
        
        # Create visualization
        fig, ax = plt.subplots(figsize=(12, len(layer_names) * 0.8))
        ax.axis('tight')
        ax.axis('off')
        
        table_data = [[name, shape, f"{params:,}"] 
                     for name, shape, params in zip(layer_names, layer_output_shapes, layer_params)]
        
        table = ax.table(cellText=table_data, 
                        colLabels=['Layer', 'Output Shape', 'Parameters'],
                        cellLoc='left',
                        loc='center',
                        colWidths=[0.3, 0.4, 0.2])
        
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1.2, 1.5)
        
        # Style the table
        for (row, col), cell in table.get_celld().items():
            if row == 0:
                cell.set_facecolor('#40466e')
                cell.set_text_props(weight='bold', color='white')
            else:
                if row % 2 == 0:
                    cell.set_facecolor('#f5f5f5')
        
        plt.title('Model Architecture Summary', fontsize=16, fontweight='bold', pad=20)
        plt.tight_layout()
        plt.savefig(os.path.join(MODEL_DIR, 'model_architecture.png'), dpi=300, bbox_inches='tight')
        plt.show()
        
        # Print total parameters
        total_params = model.count_params()
        trainable_params = sum([np.prod(v.get_shape()) for v in model.trainable_weights])
        print(f"\nTotal Parameters: {total_params:,}")
        print(f"Trainable Parameters: {trainable_params:,}")
        print(f"Non-trainable Parameters: {total_params - trainable_params:,}")
    
    def plot_error_analysis(self, images, y_true, y_pred, num_examples=5):
        """
        Plot analysis of misclassified examples.
        
        Args:
            images: Array of images
            y_true: True labels
            y_pred: Predicted labels
            num_examples: Number of misclassified examples to show
        """
        # Find misclassified indices
        misclassified = np.where(y_true != y_pred)[0]
        
        if len(misclassified) == 0:
            print("No misclassified examples found!")
            return
        
        # Select random misclassified examples
        indices = np.random.choice(misclassified, min(num_examples, len(misclassified)), replace=False)
        
        fig, axes = plt.subplots(1, len(indices), figsize=(15, 4))
        if len(indices) == 1:
            axes = [axes]
        
        for i, idx in enumerate(indices):
            axes[i].imshow(images[idx], cmap='gray')
            axes[i].set_title(f'True: {y_true[idx]}\nPred: {y_pred[idx]}', 
                             color='red', fontsize=12, fontweight='bold')
            axes[i].axis('off')
        
        plt.suptitle('Misclassified Examples Analysis', fontsize=16, fontweight='bold', y=1.05)
        plt.tight_layout()
        plt.savefig(os.path.join(MODEL_DIR, 'error_analysis.png'), dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"\nTotal Misclassified: {len(misclassified)} out of {len(y_true)} ({len(misclassified)/len(y_true):.2%})")