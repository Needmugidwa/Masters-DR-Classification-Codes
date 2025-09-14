import torch
import torch.nn as nn
from torchvision import transforms
from torch.utils.data import DataLoader
from torch.serialization import add_safe_globals
from timm.models import cait
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import os
import timm
# Configuration
MODEL_PATH = r"D:\DiabeticRetinopathy_Exp\Aptos_Clustered_CLAHE\Results\model_round_28_acc_0.8116_1757844496.pth"
TEST_DATA_DIR = r"D:\DiabeticRetinopathy_Exp\Aptos_Clustered_CLAHE\test"
BATCH_SIZE = 16
NUM_CLASSES = 5
IMG_SIZE = 224  # Should match training size
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Define the same transforms used during training
test_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

])

# Load test dataset
# Assuming you're using ImageFolder-style dataset
from torchvision.datasets import ImageFolder

test_dataset = ImageFolder(root=TEST_DATA_DIR, transform=test_transform)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

# Class names (update with your actual class names)
class_names = ['class_0', 'class_1', 'class_2', 'class_3', 'class_4' ]
#class_names = ['class_0', 'class_1','class_3']

def load_model(model_path, num_classes):
    # Create model
    model = cait.cait_xxs24_224(pretrained=False, num_classes=num_classes)

    # Load entire checkpoint (including metadata)
    checkpoint = torch.load(model_path, map_location=DEVICE, weights_only=False)

    if 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
    else:
        state_dict = checkpoint  # fallback if it's directly the state dict

    # Handle DataParallel wrapping
    if 'module.' in list(state_dict.keys())[0]:
        state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}

    # Load weights
    model.load_state_dict(state_dict, strict=False)  # Note: strict=False to ignore missing keys
    model = model.to(DEVICE)
    model.eval()

    return model

model =  load_model(MODEL_PATH,NUM_CLASSES )

# Evaluation function
def evaluate_model(model, test_loader):
    all_preds = []
    all_labels = []
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    accuracy = 100 * correct / total
    print(f'Test Accuracy: {accuracy:.2f}%')

    # Classification report
    print('\nClassification Report:')
    print(classification_report(all_labels, all_preds, target_names=class_names))

    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.show()

    return accuracy


# Run evaluation
test_accuracy = evaluate_model(model, test_loader)




# Example usage for single image prediction
# image_path = 'path/to/test_image.jpg'
# pred_class, probs = predict_single_image(image_path, model, test_transform)
# print(f'Predicted class: {class_names[pred_class]}')
# for i, prob in enumerate(probs):
#     print(f'{class_names[i]}: {prob*100:.2f}%')