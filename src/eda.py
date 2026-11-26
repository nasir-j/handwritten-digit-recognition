"""
Exploratory Data Analysis utilities.
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

NOTEBOOKS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "notebooks")
os.makedirs(NOTEBOOKS_DIR, exist_ok=True)


def plot_sample_digits(X_train, y_train, save=True):
    fig, axes = plt.subplots(10, 5, figsize=(10, 20))
    for digit in range(10):
        indices = np.where(y_train == digit)[0][:5]
        for col, idx in enumerate(indices):
            axes[digit, col].imshow(X_train[idx], cmap='gray')
            axes[digit, col].axis('off')
            if col == 0:
                axes[digit, col].set_ylabel(f'Digit {digit}', fontsize=12, rotation=0, labelpad=40)
    plt.suptitle('Sample Images from MNIST Dataset', fontsize=16, fontweight='bold', y=1.01)
    plt.tight_layout()
    if save:
        path = os.path.join(NOTEBOOKS_DIR, 'sample_digits.png')
        plt.savefig(path, bbox_inches='tight', dpi=120)
        print(f"Saved: {path}")
    plt.close()
    return path if save else None


def plot_class_distribution(y_train, y_test, save=True):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    classes = range(10)
    train_counts = [int(np.sum(y_train == c)) for c in classes]
    test_counts = [int(np.sum(y_test == c)) for c in classes]
    bars1 = ax1.bar(classes, train_counts, color='steelblue', edgecolor='black')
    ax1.set_title('Training Set Class Distribution', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Digit'); ax1.set_ylabel('Count'); ax1.set_xticks(classes)
    for bar, count in zip(bars1, train_counts):
        ax1.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 50, str(count), ha='center', va='bottom', fontsize=9)
    bars2 = ax2.bar(classes, test_counts, color='darkorange', edgecolor='black')
    ax2.set_title('Testing Set Class Distribution', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Digit'); ax2.set_ylabel('Count'); ax2.set_xticks(classes)
    for bar, count in zip(bars2, test_counts):
        ax2.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 10, str(count), ha='center', va='bottom', fontsize=9)
    plt.suptitle('MNIST Class Distribution', fontsize=16, fontweight='bold')
    plt.tight_layout()
    if save:
        path = os.path.join(NOTEBOOKS_DIR, 'class_distribution.png')
        plt.savefig(path, bbox_inches='tight', dpi=120)
        print(f"Saved: {path}")
    plt.close()
    return path if save else None


def plot_training_history(history_dict, save=True):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.plot(history_dict['accuracy'], label='Training Accuracy', color='steelblue', linewidth=2)
    ax1.plot(history_dict['val_accuracy'], label='Validation Accuracy', color='darkorange', linewidth=2)
    ax1.set_title('CNN Training vs Validation Accuracy', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Epoch'); ax1.set_ylabel('Accuracy'); ax1.legend(); ax1.grid(True, alpha=0.3)
    ax2.plot(history_dict['loss'], label='Training Loss', color='steelblue', linewidth=2)
    ax2.plot(history_dict['val_loss'], label='Validation Loss', color='darkorange', linewidth=2)
    ax2.set_title('CNN Training vs Validation Loss', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Epoch'); ax2.set_ylabel('Loss'); ax2.legend(); ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    if save:
        path = os.path.join(NOTEBOOKS_DIR, 'cnn_training_history.png')
        plt.savefig(path, bbox_inches='tight', dpi=120)
        print(f"Saved: {path}")
    plt.close()
    return path if save else None


def plot_confusion_matrix(cm, model_name, save=True):
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=range(10), yticklabels=range(10))
    ax.set_xlabel('Predicted Label', fontsize=12)
    ax.set_ylabel('True Label', fontsize=12)
    ax.set_title(f'{model_name} — Confusion Matrix', fontsize=14, fontweight='bold')
    plt.tight_layout()
    if save:
        filename = f'confusion_matrix_{model_name.lower().replace(" ", "_")}.png'
        path = os.path.join(NOTEBOOKS_DIR, filename)
        plt.savefig(path, bbox_inches='tight', dpi=120)
        print(f"Saved: {path}")
    plt.close()
    return path if save else None


def plot_pixel_intensity(X_train, save=True):
    fig, ax = plt.subplots(figsize=(10, 5))
    sample = X_train[:5000].flatten()
    ax.hist(sample, bins=50, color='steelblue', edgecolor='black', alpha=0.7)
    ax.set_title('Pixel Intensity Distribution (Training Set Sample)', fontsize=14, fontweight='bold')
    ax.set_xlabel('Pixel Value (0-255)'); ax.set_ylabel('Frequency'); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if save:
        path = os.path.join(NOTEBOOKS_DIR, 'pixel_intensity.png')
        plt.savefig(path, bbox_inches='tight', dpi=120)
        print(f"Saved: {path}")
    plt.close()
    return path if save else None
