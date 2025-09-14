import torch
import torch.nn as nn
from torchvision import transforms, datasets
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import timm
import numpy as np

# Configuration
MODEL_PATH = r"C:\Users\Gaming PC\PycharmProjects\FL0508\.venv\saved_models\model_round_14_acc_0.6159_1755630151.pth"
TEST_DATA_DIR = r"D:\Federated_Learning_DataSet_3_v2_1108\DR_Datasets_FL_Client_Datasets\Global_Test_Dataset"
BATCH_SIZE = 16
NUM_CLASSES = 3
IMG_SIZE = 224
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Test transforms
test_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Load test dataset
test_dataset = datasets.ImageFolder(root=TEST_DATA_DIR, transform=test_transform)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

# Get class names from dataset
class_names = test_dataset.classes


def load_model(model_path):
    model = timm.create_model('deit_tiny_patch16_224', pretrained=False, num_classes=NUM_CLASSES)

    # Only use weights_only=False if you completely trust the model file source
    checkpoint = torch.load(model_path, map_location=DEVICE, weights_only=False)

    # Handle different checkpoint formats
    state_dict = checkpoint.get('model_state_dict', checkpoint)

    # Remove 'module.' prefix if present (from DataParallel)
    state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}

    model.load_state_dict(state_dict, strict=False)
    model = model.to(DEVICE)
    model.eval()
    return model


# Load the trained model
model = load_model(MODEL_PATH)


def evaluate_model(model, test_loader):
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            _, preds = torch.max(outputs, 1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    # Calculate accuracy
    accuracy = (np.array(all_preds) == np.array(all_labels)).mean() * 100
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