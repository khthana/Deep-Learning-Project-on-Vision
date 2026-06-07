import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import Dataset, DataLoader, random_split
import matplotlib.pyplot as plt
from pathlib import Path

# Define relevant variables for the ML task
batch_size = 32
num_classes = 10
learning_rate = 0.0005
num_epochs = 31

# Device will determine whether to run the training on GPU or CPU.
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class CIFAR10Dataset(Dataset):
    def __init__(self, root='./data', train=True, transform=None):
        self.cifar10 = datasets.CIFAR10(root=root, train=train, download=True, transform=transform)

    def __len__(self):
        return len(self.cifar10)

    def __getitem__(self, idx):
        return self.cifar10[idx]

# กำหนด transforms
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465),(0.2023, 0.1994, 0.2010))
    ])

# สร้าง dataset
full_dataset = CIFAR10Dataset(root=Path(__file__).parent / 'data', transform=transform)

# แบ่ง dataset เป็น training set และ testing set
train_size = int(0.8 * len(full_dataset))
test_size = len(full_dataset) - train_size
train_dataset, test_dataset = random_split(full_dataset, [train_size, test_size])

print(f"training set: {len(train_dataset)}")
print(f"testing set: {len(test_dataset)}")

# สร้าง DataLoader
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

# กำหนดชื่อคลาสของ CIFAR-10
classes = ('plane', 'car', 'bird', 'cat', 'deer',
           'dog', 'frog', 'horse', 'ship', 'truck')

# Convolutional Layer 1:
#     รับภาพขนาด 32x32x3 (RGB image)
#     ใช้ฟิลเตอร์ขนาด 3x3x3 จำนวน 64 ตัว พร้อม stride 1 และ padding 1 เพื่อลดขนาดของภาพให้อยู่ในขนาด 32x32x64
# Max Pooling 1:
#     ลดขนาดของภาพจาก 32x32x64 เป็น 16x16x64 โดยใช้ขนาดฟิลเตอร์ 2x2 และ stride 2
#
# Convolutional Layer 2:
#     ใช้ฟิลเตอร์ขนาด 3x3x64 จำนวน 192 ตัว พร้อม padding 1 ทำให้ขนาดของภาพเป็น 16x16x192
# Max Pooling 2:
#     ลดขนาดของภาพจาก 16x16x192 เป็น 8x8x192 โดยใช้ขนาดฟิลเตอร์ 2x2 และ stride 2
#
# Convolutional Layer 3:
#     ใช้ฟิลเตอร์ขนาด 3x3x192 จำนวน 384 ตัว พร้อม padding 1 ทำให้ขนาดของภาพเป็น 8x8x384
#
# Convolutional Layer 4:
#     ใช้ฟิลเตอร์ขนาด 3x3x384 จำนวน 256 ตัว พร้อม padding 1 ทำให้ขนาดของภาพเป็น 8x8x256
#
# Convolutional Layer 5:
#     ใช้ฟิลเตอร์ขนาด 3x3x256 จำนวน 256 ตัว พร้อม padding 1 ทำให้ขนาดของภาพเป็น 8x8x256
# Max Pooling 3:
#     ลดขนาดของภาพจาก 8x8x256 เป็น 4x4x256 โดยใช้ขนาดฟิลเตอร์ 2x2 และ stride 2

# Fully Connected Layers:
#     แปลง feature map ขนาด 4x4x256 เป็นเวกเตอร์ขนาด 4096 (จาก 256 * 4 * 4) และเชื่อมต่อกับ Fully Connected Layer แรกที่มี 4096 นิวรอน
#     Fully Connected Layer ที่สองมี 4096 นิวรอน
#     Fully Connected Layer สุดท้ายมี 10 นิวรอน ซึ่งเท่ากับจำนวนคลาสที่ต้องการทำนาย

class SmallAlexNet(nn.Module):
    def __init__(self, num_classes=10):
        super(SmallAlexNet, self).__init__()
        
        # Define layers manually
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(64, 192, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(192, 384, kernel_size=3, padding=1)
        self.conv4 = nn.Conv2d(384, 256, kernel_size=3, padding=1)
        self.conv5 = nn.Conv2d(256, 256, kernel_size=3, padding=1)
        
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.dropout = nn.Dropout()
        
        # Fully Connected Layers
        self.fc1 = nn.Linear(256 * 4 * 4, 4096)
        self.fc2 = nn.Linear(4096, 4096)
        self.fc3 = nn.Linear(4096, num_classes)
        
    def forward(self, x):
        # Convolutional Layers with ReLU and Max Pooling
        x = F.relu(self.conv1(x))       # Conv2d(3, 64, kernel_size=3, stride=1, padding=1)
        x = self.maxpool(x)
        
        x = F.relu(self.conv2(x))       # nn.Conv2d(64, 192, kernel_size=3, padding=1)
        x = self.maxpool(x)
        
        x = F.relu(self.conv3(x))       # nn.Conv2d(192, 384, kernel_size=3, padding=1)
        
        x = F.relu(self.conv4(x))       # nn.Conv2d(384, 256, kernel_size=3, padding=1)
        
        x = F.relu(self.conv5(x))       # nn.Conv2d(256, 256, kernel_size=3, padding=1)
        x = self.maxpool(x)
        
        # Flatten the output from convolutional layers
        x = torch.flatten(x, 1)
        
        # Fully Connected Layers with ReLU and Dropout
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        
        x = self.fc3(x)
        
        return x

    
# ตรวจสอบการใช้ CUDA
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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

torch.manual_seed(42)
model = SmallAlexNet(10).to(device)  # ย้ายโมเดลไปยัง GPU

# Loss function and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.001, momentum=0.9)
# optimizer = torch.optim.RMSprop(model.parameters(), lr=0.0005, alpha=0.99, eps=1e-08, weight_decay=1e-5, momentum=0.9)
# optimizer = torch.optim.Adam(model.parameters(), lr=0.0005, betas=(0.9, 0.999), eps=1e-08, weight_decay=1e-5)

# เรียกใช้ฟังก์ชัน train_model
model, training_logs = train_model(model, train_loader, test_loader, criterion, optimizer, epochs=50)
plot_graph(training_logs)
