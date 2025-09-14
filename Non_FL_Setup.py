import os

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import timm
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
import gc
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
import time

# Set random seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)
torch.cuda.manual_seed_all(42)

# Data Transforms
transform_train = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.2, hue=0.02),
    transforms.GaussianBlur(kernel_size=3),
    transforms.RandomErasing(p=0.3),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

transform_val = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


def load_model():
    model = timm.create_model('cait_xxs24_224', pretrained=True, drop_rate=0.3, attn_drop_rate=0.2)
    num_classes = 5

    # Freeze all layers first
    for param in model.parameters():
        param.requires_grad = False

    # Unfreeze the last few blocks and head
    for name, param in model.named_parameters():
        if 'blocks.22' in name or 'blocks.23' in name or 'head' in name:
            param.requires_grad = True

    # Modify the head
    if hasattr(model, 'head'):
        model.head = nn.Linear(model.head.in_features, num_classes)
    else:
        model.reset_classifier(num_classes)

    return model


class MetricsTracker:
    """Track and visualize training metrics"""

    def __init__(self):
        self.metrics = defaultdict(list)
        self.best_accuracy = 0.0
        self.best_epoch = 0
        self.final_val_accuracy = 0.0

    def update(self, epoch, metric_type, value):
        """Update metrics storage"""
        if value is not None:
            self.metrics[f"{metric_type}_values"].append(value)
            self.metrics[f"{metric_type}_epochs"].append(epoch)

            if metric_type == "val_accuracy" and value > self.best_accuracy:
                self.best_accuracy = value
                self.best_epoch = epoch
                self.metrics["best_model_state"] = None  # You can store model state here

            # Store final validation accuracy
            if metric_type == "val_accuracy":
                self.final_val_accuracy = value

    def plot_metrics(self, filename="training_metrics.png"):
        """Generate comprehensive training visualization"""
        plt.figure(figsize=(20, 15))

        # Training and Validation Loss
        plt.subplot(2, 2, 1)
        if "train_loss_values" in self.metrics:
            plt.plot(self.metrics["train_loss_epochs"], self.metrics["train_loss_values"],
                     "b-o", label="Training Loss", linewidth=2, markersize=4)
        #if "val_loss_values" in self.metrics:
            #plt.plot(self.metrics["val_loss_epochs"], self.metrics["val_loss_values"],
                    # "r-o", label="Validation Loss", linewidth=2, markersize=4)
        plt.title("Training")
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.grid(True, alpha=0.3)
        plt.legend()

        # Training and Validation Accuracy
        plt.subplot(2, 2, 2)
        if "train_accuracy_values" in self.metrics:
            plt.plot(self.metrics["train_accuracy_epochs"], self.metrics["train_accuracy_values"],
                     "g-o", label="Training Accuracy", linewidth=2, markersize=4)
        if "val_accuracy_values" in self.metrics:
            plt.plot(self.metrics["val_accuracy_epochs"], self.metrics["val_accuracy_values"],
                     "m-o", label="Validation Accuracy", linewidth=2, markersize=4)
            # Mark best accuracy
            plt.scatter(self.best_epoch, self.best_accuracy, c='gold', s=200,
                        edgecolors='black', label=f'Best Val: {self.best_accuracy:.2f}')
        plt.title("Training vs Validation Accuracy")
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.ylim(0, 1)
        plt.grid(True, alpha=0.3)
        plt.legend()

        '''
        # Learning Rate (if tracked)
        if "lr_values" in self.metrics:
            plt.subplot(2, 2, 3)
            plt.plot(self.metrics["lr_epochs"], self.metrics["lr_values"],
                     "c-o", label="Learning Rate", linewidth=2, markersize=4)
            plt.title("Learning Rate Schedule")
            plt.xlabel('Epoch')
            plt.ylabel('Learning Rate')
            plt.yscale('log')
            plt.grid(True, alpha=0.3)
            plt.legend()
        '''
        # Empty subplot for text summary
        plt.subplot(2, 2, 4)
        plt.axis('off')

        # Create summary text
        summary_text = []
        if "train_accuracy_values" in self.metrics:
            final_train_acc = self.metrics["train_accuracy_values"][-1]
            summary_text.append(f"Final Train Acc: {final_train_acc:.4f}")
        if "val_accuracy_values" in self.metrics:
            final_val_acc = self.metrics["val_accuracy_values"][-1]
            summary_text.append(f"Final Val Acc: {final_val_acc:.4f}")
        if "best_accuracy" in self.metrics:
            summary_text.append(f"Best Val Acc: {self.best_accuracy:.4f} (Epoch {self.best_epoch})")

        plt.text(0.1, 0.9, "\n".join(summary_text), fontsize=12,
                 verticalalignment='top', bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))

        plt.tight_layout()
        os.makedirs("results", exist_ok=True)
        timestamp = int(time.time())
        filename = f"training_metrics_{timestamp}.png"
        plot_path = os.path.join("results", filename)
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Training metrics plot saved to {plot_path}")


def train_model(model, train_loader, val_loader, epochs, device, metrics_tracker):
    """Complete training function with metrics tracking and model saving"""
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=0.0001, weight_decay=0.1)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    model.to(device)

    # Create directory for all models if it doesn't exist
    os.makedirs("results/all_models", exist_ok=True)

    # Track best accuracy
    best_accuracy = 0.0

    for epoch in range(epochs):
        # Training phase
        model.train()
        running_loss, correct, total = 0.0, 0, 0

        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

        train_loss = running_loss / len(train_loader.dataset)
        train_acc = correct / total

        # Validation phase
        val_loss, val_acc = evaluate_model(model, val_loader, criterion, device)

        # Update learning rate
        current_lr = scheduler.get_last_lr()[0]
        scheduler.step()

        # Update metrics tracker
        metrics_tracker.update(epoch, "train_loss", train_loss)
        metrics_tracker.update(epoch, "train_accuracy", train_acc)
        metrics_tracker.update(epoch, "val_loss", val_loss)
        metrics_tracker.update(epoch, "val_accuracy", val_acc)
        metrics_tracker.update(epoch, "lr", current_lr)

        # Save model for this epoch if it's the best so far
        if val_acc > best_accuracy:
            best_accuracy = val_acc
            best_model_name = f"cait_xxs24_epoch{epoch + 1:02d}_valacc{val_acc:.4f}_best.pth"
            torch.save(model.state_dict(), f"results/all_models/{best_model_name}")
            print(f"  New best model saved: {best_model_name}")

        # Always save the current model
        epoch_model_name = f"cait_xxs24_epoch{epoch + 1:02d}_valacc{val_acc:.4f}.pth"
        torch.save(model.state_dict(), f"results/all_models/{epoch_model_name}")

        print(f"Epoch {epoch + 1}/{epochs}:")
        print(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
        print(f"  Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
        print(f"  Learning Rate: {current_lr:.6f}")
        print(f"  Model saved as: {epoch_model_name}")
        print("-" * 50)

        # Memory cleanup
        torch.cuda.empty_cache()
        gc.collect()

    return model, val_acc  # Return both model and final validation accuracy


def evaluate_model(model, data_loader, criterion, device):
    """Evaluate model performance"""
    model.eval()
    loss, correct, total = 0.0, 0, 0

    with torch.no_grad():
        for inputs, labels in data_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss += criterion(outputs, labels).item() * inputs.size(0)
            _, predicted = outputs.max(1)
            correct += predicted.eq(labels).sum().item()
            total += labels.size(0)

    return loss / len(data_loader.dataset), correct / total


def plot_confusion_matrix(model, data_loader, device, class_names):
    """Plot confusion matrix"""
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for inputs, labels in data_loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())

    cm = confusion_matrix(all_labels, all_preds)

    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig('results/confusion_matrix.png', dpi=300)
    plt.close()

    # Print classification report
    print("\nClassification Report:")
    print(classification_report(all_labels, all_preds, target_names=class_names))


def main():
    # Load datasets
    train_dataset = datasets.ImageFolder(
        r"D:\DiabeticRetinopathy_Exp\Dataset_class_0_12_34\Cluster Dataset 1\train",
        transform=transform_train
    )

    val_dataset = datasets.ImageFolder(
        r"D:\DiabeticRetinopathy_Exp\Dataset_class_0_12_34\Cluster Dataset 1\val",
        transform=transform_val
    )

    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=16,
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=16,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )

    # Get class names
    class_names = train_dataset.classes
    print(f"Classes: {class_names}")
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")

    # Initialize model and metrics tracker
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = load_model()
    metrics_tracker = MetricsTracker()

    # Print model summary
    print(f"Model: CaiT xxs24")
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Train the model
    print("Starting training...")
    trained_model, final_val_accuracy = train_model(
        model, train_loader, val_loader,
        epochs=30, device=device, metrics_tracker=metrics_tracker
    )

    # Generate plots
    timestamp = int(time.time())
    plot_name = f"training_curves_{timestamp}.png"
    metrics_tracker.plot_metrics( plot_name)
    #plot_confusion_matrix(trained_model, val_loader, device, class_names)

    # Save final model with accuracy in filename

    accuracy_percentage = int(final_val_accuracy * 100)
    final_model_name = f"cait_xxs24_acc{accuracy_percentage:02d}_{timestamp}.pth"
    torch.save(trained_model.state_dict(), f"saved_models/{final_model_name}")
    print(f"Training completed! Model saved as: {final_model_name}")
    print(f"Final validation accuracy: {final_val_accuracy:.4f} ({accuracy_percentage}%)")


if __name__ == "__main__":
    main()