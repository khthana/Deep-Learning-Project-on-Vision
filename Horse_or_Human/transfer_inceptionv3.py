import os
import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from pathlib import Path
from glob import glob
from PIL import Image
import matplotlib.pyplot as plt

class HHDataset(Dataset):
    def __init__(self, image_dir, transform=None):
        self.root_dir = Path(image_dir).resolve()
        self.transform = transform
        try:
            self.image_labels = [(str(path), path.parent.name) 
                                 for path in self.root_dir.glob("*/*")]
        except PermissionError:
            print(f"Permission denied when accessing {self.root_dir}")
            print("Please check folder permissions and try again.")
            self.image_labels = []
        
        if len(self.image_labels) == 0:
            print(f"Warning: No images found in {self.root_dir}")
            print(f"Subdirectories: {[x.name for x in self.root_dir.iterdir() if x.is_dir()]}")

    def __len__(self):
        return len(self.image_labels)
   
    def __getitem__(self, idx):
        image_path, label = self.image_labels[idx]
        image = Image.open(image_path).convert('RGB')
        label = int(label == 'humans')
        
        if self.transform:
            image = self.transform(image)
        
        return image, label

# Define transforms
transform = transforms.Compose([
    transforms.RandomResizedCrop(299),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def train_model(model, train_loader, test_loader, criterion, optimizer, epochs=20):
    training_logs = {"train_loss": [], "train_acc": [], "validate_loss": [], "validate_acc": []}
    print("-" * 80)
    for epoch in range(epochs):
        model.train()
        train_loss, correct = 0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            output = model(images)
            if isinstance(output, tuple):
                output = output[0]  # ใช้เฉพาะค่าเอาท์พุตหลัก

            loss = criterion(output, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            correct += (output.argmax(1) == labels).float().sum().item()

        training_logs["train_loss"].append(train_loss / len(train_loader))
        training_logs["train_acc"].append(correct / len(train_loader.dataset))

        model.eval()
        test_loss, correct = 0, 0
        with torch.no_grad():
            for test_images, test_labels in test_loader:
                test_images, test_labels = test_images.to(device), test_labels.to(device)
                output = model(test_images)
                if isinstance(output, tuple):
                    output = output[0]  # ใช้เฉพาะค่าเอาท์พุตหลัก
                test_loss += criterion(output, test_labels).item()
                correct += (output.argmax(1) == test_labels).float().sum().item()

        training_logs["validate_loss"].append(test_loss / len(test_loader))
        training_logs["validate_acc"].append(correct / len(test_loader.dataset))

        if epoch % 5 == 0:
            print(f"Epoch {epoch}".ljust(10),
                  f"train loss {training_logs['train_loss'][-1]:.5f}",
                  f"train acc {training_logs['train_acc'][-1]:.5f}",
                  f"validate loss {training_logs['validate_loss'][-1]:.5f}",
                  f"validate acc {training_logs['validate_acc'][-1]:.5f}")
            print("-" * 80)

    return model, training_logs

def plot_graph(history):
    fig, (ax1, ax2) = plt.subplots(1, 2)
    fig.set_figwidth(10)
    fig.suptitle("Train vs Validation")
    ax1.plot(history["train_acc"], label="Train")
    ax1.plot(history["validate_acc"], label="Validation")
    ax1.legend()
    ax1.set_title("Accuracy")

    ax2.plot(history["train_loss"], label="Train")
    ax2.plot(history["validate_loss"], label="Validation")
    ax2.legend()
    ax2.set_title("Loss")
    plt.show()

# ใช้ relative path
script_dir = Path(__file__).parent
train_dataset = HHDataset(image_dir=script_dir / 'data/train', transform=transform)
val_dataset = HHDataset(image_dir=script_dir / 'data/test', transform=transform)

# Load data
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

print(f"Train dataset path: {train_dataset.root_dir}")
print(f"Validation dataset path: {val_dataset.root_dir}")

# Example usage
for images, labels in train_loader:
    print(f"Batch shape: {images.size()}, Labels shape: {labels.size()}")
    break

# ตรวจสอบการใช้ CUDA
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

torch.manual_seed(42)
model = models.inception_v3(weights=models.Inception_V3_Weights.DEFAULT)
num_classes = 2
model.fc = nn.Linear(model.fc.in_features, num_classes)
model = model.to(device)

# Loss function and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.001, momentum=0.9)
# optimizer = torch.optim.RMSprop(model.parameters(), lr=0.0005, alpha=0.99, eps=1e-08, weight_decay=1e-5, momentum=0.9)
# optimizer = torch.optim.Adam(model.parameters(), lr=0.0005, betas=(0.9, 0.999), eps=1e-08, weight_decay=1e-5)

# เรียกใช้ฟังก์ชัน train_model
model, training_logs = train_model(model, train_loader, val_loader, criterion, optimizer, epochs=25)
plot_graph(training_logs)
