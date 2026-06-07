import os
import torch
import torch.nn as nn
from torchvision import datasets, transforms
# from torchvision.transforms import functional as F
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from pathlib import Path
from glob import glob
from PIL import Image
import matplotlib.pyplot as plt

class HHDataset(Dataset):
    def __init__(self, image_dir, transform=None):
        # ใช้ Path เพื่อสร้าง relative path
        self.root_dir = Path(image_dir).resolve()
        self.transform = transform
        try:
            self.image_labels = [(str(path), path.parent.name) 
                                 for path in self.root_dir.glob("*/*")]
            # print(f"Found {len(self.image_labels)} images in {self.root_dir}")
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
        
        # print(f"Image shape: {image.shape}, Label: {label}")  # เพิ่มบรรทัดนี้เพื่อตรวจสอบ
        return image, label

# Define transforms
transform = transforms.Compose([
    transforms.Lambda(lambda img: img.convert('RGB') if img.mode != 'RGB' else img),
    transforms.Resize((224, 224)),
    # transforms.RandomAffine(degrees=(-10, 10), translate=(0.0, 0.1), scale=(1, 1)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Model definition
class HHModel(nn.Module):
    def __init__(self):
        super(HHModel, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, stride=1, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)
        self.conv2 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, stride=1, padding=1)
        self.conv3 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=1)
        self.conv4 = nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, stride=1, padding=1)

        self.fc1 = nn.Linear(64 * 7 * 7, 512) 
        self.dropout = nn.Dropout(0.5)
        self.dropout2d = nn.Dropout2d(0.25)
        self.fc2 = nn.Linear(512, 2)  # เปลี่ยนเป็น 2 classes: human และ not human

    def forward(self, x):
        # print(f"Input shape: {x.shape}")
        x = self.conv1(x)
        x = F.relu(x)
        # print(f"After conv1: {x.shape}")
        # x = self.dropout2d(self.pool(x))
        x = self.pool(x)
        # print(f"After pool1: {x.shape}")
        x = self.conv2(x)
        x = F.relu(x)
        # print(f"After conv2: {x.shape}")
        # x = self.dropout2d(self.pool(x))
        x = self.pool(x)
        # print(f"After pool2: {x.shape}")
        x = self.conv3(x)
        x = F.relu(x)
        # print(f"After conv3: {x.shape}")
        # x = self.dropout2d(self.pool(x))
        x = self.pool(x)
        # print(f"After pool3: {x.shape}")
        x = F.relu(self.conv4(x))
        # print(f"After conv4: {x.shape}")
        # x = self.dropout2d(self.pool(x))
        x = self.pool(x)
        # print(f"After pool4: {x.shape}")
        x = F.relu(self.conv4(x))
        # print(f"After conv5: {x.shape}")
        # x = self.dropout2d(self.pool(x))
        x = self.pool(x)
        # print(f"After pool5: {x.shape}")
        x = x.view(-1, 64 * 7 * 7)
        # print(f"Flatten: {x.shape}")
        x = F.relu(self.fc1(x))
        # print(f"After FC1: {x.shape}")
        x = self.dropout(x)
        x = self.fc2(x)
        # print(f"After FC2: {x.shape}")
        
        return F.log_softmax(x, dim=1)
    
# Input shape: torch.Size([32, 3, 224, 224])
# After conv1: torch.Size([32, 16, 224, 224])
# After pool1: torch.Size([32, 16, 112, 112])
# After conv2: torch.Size([32, 32, 112, 112])
# After pool2: torch.Size([32, 32, 56, 56])
# After conv3: torch.Size([32, 64, 56, 56])
# After pool3: torch.Size([32, 64, 28, 28])
# After conv4: torch.Size([32, 64, 28, 28])
# After pool4: torch.Size([32, 64, 14, 14])
# After conv5: torch.Size([32, 64, 14, 14])
# After pool5: torch.Size([32, 64, 7, 7])
# Flatten: torch.Size([32, 3136])
# After FC1: torch.Size([32, 512])
# After FC2: torch.Size([32, 2])

def train_model(model, train_loader, test_loader, criterion, optimizer, epochs=20):
    training_logs = {"train_loss": [], "train_acc": [], "validate_loss": [], "validate_acc": []}
    print("-" * 80)
    for epoch in range(epochs):
        model.train()  # ตั้งค่าโมเดลให้อยู่ในโหมดการฝึก
        train_loss, correct = 0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)  # ย้ายข้อมูลไปยัง GPU
            # print(f"Input shape: {images.shape}, Labels shape: {labels.shape}")

            output = model(images)
            # print(f"Output shape: {output.shape}, Labels shape: {labels.shape}")
            loss = criterion(output, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            correct += (output.argmax(1) == labels).float().sum().item()

        # save training logs
        training_logs["train_loss"].append(train_loss / len(train_loader))
        training_logs["train_acc"].append(correct / len(train_loader.dataset))

        # Evaluation
        model.eval()  # ตั้งค่าโมเดลให้อยู่ในโหมดการประเมินผล
        test_loss, correct = 0, 0
        for test_images, test_labels in test_loader:
            test_images, test_labels = test_images.to(device), test_labels.to(device)  # ย้ายข้อมูลไปยัง GPU
            output = model(test_images)
            test_loss += criterion(output, test_labels).item()
            correct += (output.argmax(1) == test_labels).float().sum().item()

        # save validation logs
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

# print(f"Script directory: {script_dir}")
print(f"Train dataset path: {train_dataset.root_dir}")
print(f"Validation dataset path: {val_dataset.root_dir}")

# Example usage
for images, labels in train_loader:
    print(f"Batch shape: {images.size()}, Labels shape: {labels.size()}")
    break

# ตรวจสอบการใช้ CUDA
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

torch.manual_seed(42)
model = HHModel().to(device)  # ย้ายโมเดลไปยัง GPU
# summary(model, input_size=(1, 3, 224, 224))

# Loss function and optimizer
criterion = nn.CrossEntropyLoss()
# optimizer = torch.optim.SGD(model.parameters(), lr=0.001)
optimizer = torch.optim.RMSprop(model.parameters(), lr=0.0005, alpha=0.99, eps=1e-08, weight_decay=1e-5, momentum=0.9)
# optimizer = torch.optim.Adam(model.parameters(), lr=0.0005, betas=(0.9, 0.999), eps=1e-08, weight_decay=1e-5)

# เรียกใช้ฟังก์ชัน train_model
model, training_logs = train_model(model, train_loader, val_loader, criterion, optimizer, epochs=50)
plot_graph(training_logs)

