import torch
import torch.nn as nn
from torchvision import transforms, models
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Configuration
MODEL_PATH = r"D:\DiabeticRetinopathy_Exp\Aptos_Clustered\Results\Resnet\model_round_26_acc_0.8152_1757622158.pth"
TEST_DATA_DIR = r"D:\DiabeticRetinopathy_Exp\Aptos_Clustered\test"
BATCH_SIZE = 16
NUM_CLASSES = 5
IMG_SIZE = 224
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Define the same transforms used during training
test_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Load test dataset
test_dataset = ImageFolder(root=TEST_DATA_DIR, transform=test_transform)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

# Class names
class_names = ['class_0', 'class_1', 'class_2', 'class_3','class_4']


def load_resnet50_model(model_path, num_classes):
    """Load ResNet50 model with custom classifier"""
    # Create model
    model = models.resnet50(pretrained=False)

    # Modify the final fully connected layer
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)

    # Load entire checkpoint
    checkpoint = torch.load(model_path, map_location=DEVICE, weights_only=False)

    # Handle different checkpoint formats
    if isinstance(checkpoint, dict):
        if 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        elif 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        else:
            state_dict = checkpoint
    else:
        state_dict = checkpoint

    # Handle DataParallel wrapping
    if isinstance(state_dict, dict) and 'module.' in list(state_dict.keys())[0]:
        state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}

    # Load weights
    model.load_state_dict(state_dict, strict=False)  # strict=False to ignore missing keys
    model = model.to(DEVICE)
    model.eval()

    return model


# Load the model
model = load_resnet50_model(MODEL_PATH, NUM_CLASSES)

# Print model architecture info
print(f"Model architecture: ResNet50")
print(f"Number of parameters: {sum(p.numel() for p in model.parameters()):,}")
print(f"Device: {DEVICE}")


# Evaluation function
def evaluate_model(model, test_loader):
    all_preds = []
    all_labels = []
    all_probs = []
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            _, predicted = torch.max(outputs.data, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    accuracy = 100 * correct / total
    print(f'Test Accuracy: {accuracy:.2f}%')
    print(f'Number of test samples: {total}')

    # Classification report
    print('\nClassification Report:')
    print(classification_report(all_labels, all_preds, target_names=class_names, digits=4))

    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix - ResNet50')
    plt.tight_layout()
    plt.savefig('resnet50_confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.show()

    # Calculate per-class accuracy
    class_correct = [0] * NUM_CLASSES
    class_total = [0] * NUM_CLASSES

    for i in range(len(all_labels)):
        label = all_labels[i]
        pred = all_preds[i]
        class_total[label] += 1
        if label == pred:
            class_correct[label] += 1

    print('\nPer-class accuracy:')
    for i in range(NUM_CLASSES):
        if class_total[i] > 0:
            acc = 100 * class_correct[i] / class_total[i]
            print(f'{class_names[i]}: {acc:.2f}% ({class_correct[i]}/{class_total[i]})')
        else:
            print(f'{class_names[i]}: No samples')

    return accuracy, all_probs, all_preds, all_labels


# Run evaluation
test_accuracy, all_probs, all_preds, all_labels = evaluate_model(model, test_loader)







# Additional analysis: Top-1 and Top-2 accuracy
def calculate_topk_accuracy(probs, labels, k=2):
    """Calculate top-k accuracy"""
    topk_preds = np.argsort(probs, axis=1)[:, -k:]
    correct = 0
    for i, label in enumerate(labels):
        if label in topk_preds[i]:
            correct += 1
    return 100 * correct / len(labels)


top2_accuracy = calculate_topk_accuracy(all_probs, all_labels, k=2)
print(f'\nTop-2 Accuracy: {top2_accuracy:.2f}%')

# Save results to file
results = {
    'accuracy': test_accuracy,
    'top2_accuracy': top2_accuracy,
    'predictions': all_preds,
    'labels': all_labels,
    'probabilities': all_probs
}

print(f"\nResults saved to: resnet50_evaluation_results.npy")