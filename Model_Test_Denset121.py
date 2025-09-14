import torch
import torch.nn as nn
from torchvision import transforms, models
from torch.utils.data import DataLoader
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import os
from PIL import Image
import torch.nn.functional as F

# Configuration
MODEL_PATH = r"D:\DiabeticRetinopathy_Exp\Dataset_class_0_12_34\Cluster Dataset 1\Results non FL\densenet\densenet121_epoch30_valacc0.6983.pth"
TEST_DATA_DIR = r"D:\DiabeticRetinopathy_Exp\Dataset_class_0_12_34\Cluster Dataset 1\test"
BATCH_SIZE = 16
NUM_CLASSES = 5
IMG_SIZE = 224  # DenseNet121 expects 224x224
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Define the same transforms used during training
test_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Load test dataset
from torchvision.datasets import ImageFolder

test_dataset = ImageFolder(root=TEST_DATA_DIR, transform=test_transform)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

# Get class names from dataset folder structure
class_names = test_dataset.classes
print(f"Class names detected: {class_names}")


def load_densenet_model(model_path, num_classes):
    """Load DenseNet121 model with the same architecture as used during training"""
    # Create DenseNet121 model
    model = models.densenet121(weights=None)  # We'll load weights from checkpoint

    # Replace the classifier with the same structure as training
    in_features = model.classifier.in_features
    model.classifier = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(in_features, 512),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(512, num_classes)
    )

    # Load checkpoint
    checkpoint = torch.load(model_path, map_location=DEVICE, weights_only=False)
    print(f"Checkpoint keys: {list(checkpoint.keys())}")

    # Extract model state dict
    if 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
        print("Loaded from 'model_state_dict'")
    elif 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
        print("Loaded from 'state_dict'")
    else:
        state_dict = checkpoint
        print("Loaded entire checkpoint as state dict")

    # Handle DataParallel wrapping if present
    if state_dict and 'module.' in list(state_dict.keys())[0]:
        state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
        print("Removed 'module.' prefix from state dict keys")

    # Load weights
    try:
        model.load_state_dict(state_dict, strict=True)
        print("Model loaded successfully with strict=True")
    except RuntimeError as e:
        print(f"Strict loading failed: {e}")
        print("Trying strict=False...")
        model.load_state_dict(state_dict, strict=False)
        print("Model loaded with strict=False (some keys ignored)")

    model = model.to(DEVICE)
    model.eval()

    print(f"Model loaded on {DEVICE}")
    print(f"Number of parameters: {sum(p.numel() for p in model.parameters()):,}")

    return model


# Load the model
model = load_densenet_model(MODEL_PATH, NUM_CLASSES)


# Enhanced evaluation function
def evaluate_model(model, test_loader):
    all_preds = []
    all_labels = []
    all_probs = []
    correct = 0
    total = 0
    running_loss = 0.0
    criterion = nn.CrossEntropyLoss()

    with torch.no_grad():
        for batch_idx, (images, labels) in enumerate(test_loader):
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, labels)
            running_loss += loss.item() * images.size(0)

            probs = F.softmax(outputs, dim=1)
            _, predicted = torch.max(outputs.data, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

            if (batch_idx + 1) % 10 == 0:
                print(f'Processed {batch_idx + 1} batches...')

    avg_loss = running_loss / total
    accuracy = 100 * correct / total

    print(f'\n{"=" * 60}')
    print(f'DenseNet121 Test Results:')
    print(f'{"=" * 60}')
    print(f'Average Loss: {avg_loss:.4f}')
    print(f'Test Accuracy: {accuracy:.2f}%')
    print(f'Correct: {correct}/{total}')
    print(f'{"=" * 60}')

    # Classification report
    print('\nDetailed Classification Report:')
    print(classification_report(all_labels, all_preds, target_names=class_names, digits=4))

    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Number of Samples'})
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.title('Confusion Matrix - DenseNet121', fontsize=14)
    plt.xticks(rotation=45)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig('densenet_confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.show()

    # Calculate per-class accuracy
    class_correct = [0] * NUM_CLASSES
    class_total = [0] * NUM_CLASSES

    for i in range(len(all_labels)):
        label = all_labels[i]
        class_total[label] += 1
        if all_preds[i] == label:
            class_correct[label] += 1

    print('\nPer-class Accuracy:')
    for i in range(NUM_CLASSES):
        if class_total[i] > 0:
            acc = 100 * class_correct[i] / class_total[i]
            print(f'{class_names[i]}: {acc:.2f}% ({class_correct[i]}/{class_total[i]})')
        else:
            print(f'{class_names[i]}: No samples')

    return accuracy, avg_loss, all_probs


# Function for single image prediction
def predict_single_image(image_path, model, transform):
    """Predict a single image and return detailed results"""
    # Load and preprocess image
    image = Image.open(image_path).convert('RGB')
    image_tensor = transform(image).unsqueeze(0).to(DEVICE)

    # Predict
    with torch.no_grad():
        outputs = model(image_tensor)
        probs = F.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probs, 1)

    return predicted.item(), probs.cpu().numpy()[0], confidence.item()


def predict_multiple_images(image_paths, model, transform):
    """Predict multiple images and return detailed results"""
    results = []
    for image_path in image_paths:
        if os.path.exists(image_path):
            pred_class, probs, confidence = predict_single_image(image_path, model, transform)
            results.append({
                'image_path': image_path,
                'predicted_class': pred_class,
                'class_name': class_names[pred_class],
                'confidence': confidence,
                'probabilities': probs,
                'probabilities_dict': {class_names[i]: float(probs[i]) for i in range(len(class_names))}
            })
        else:
            print(f"Image not found: {image_path}")

    return results


# Run evaluation
print("Starting DenseNet121 evaluation...")
test_accuracy, test_loss, all_probs = evaluate_model(model, test_loader)
'''
# Example usage for single image prediction
print("\n" + "=" * 60)
print("Single Image Prediction Example:")
print("=" * 60)

# Get a sample image from test dataset for demonstration
sample_image_path = None
for root, dirs, files in os.walk(TEST_DATA_DIR):
    if files:
        sample_image_path = os.path.join(root, files[0])
        break

if sample_image_path:
    pred_class, probs, confidence = predict_single_image(sample_image_path, model, test_transform)
    print(f'Image: {os.path.basename(sample_image_path)}')
    print(f'Predicted class: {class_names[pred_class]}')
    print(f'Confidence: {confidence:.2%}')
    print('Class probabilities:')
    for i, prob in enumerate(probs):
        print(f'  {class_names[i]}: {prob * 100:.2f}%')
else:
    print("No sample image found for demonstration")
'''
# Save results to file
results = {
    'accuracy': test_accuracy,
    'loss': test_loss,
    'predictions': all_probs,
    'class_names': class_names,
    'model_type': 'DenseNet121'
}

torch.save(results, 'densenet_test_results.pth')
print("\nResults saved to 'densenet_test_results.pth'")
'''
# Additional analysis
print("\n" + "=" * 60)
print("Additional Analysis:")
print("=" * 60)

# Calculate confidence statistics
confidences = [max(probs) for probs in all_probs]
print(f"Average confidence: {np.mean(confidences):.4f}")
print(f"Confidence std: {np.std(confidences):.4f}")
print(f"Min confidence: {np.min(confidences):.4f}")
print(f"Max confidence: {np.max(confidences):.4f}")
'''
print(f"\nEvaluation completed successfully!")