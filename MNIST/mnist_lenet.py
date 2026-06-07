import numpy as np
import struct
import os
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# ตรวจสอบการใช้ CUDA
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

seed = 12
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.backends.cudnn.deterministic = True

def read_idx(filename):
    with open(filename, 'rb') as f:
        magic = struct.unpack(">I", f.read(4))[0]
        if magic == 2051:  # เป็นไฟล์ image
            num_images, rows, cols = struct.unpack(">III", f.read(12))
            images = np.frombuffer(f.read(), dtype=np.uint8).reshape(num_images, rows, cols).copy()
            return images
        elif magic == 2049:  # เป็นไฟล์ label
            num_labels = struct.unpack(">I", f.read(4))[0]
            labels = np.frombuffer(f.read(), dtype=np.uint8).copy()
            return labels
        else:
            raise ValueError("Invalid magic number in IDX file")

class MNISTDataset(Dataset):
    def __init__(self, images_path, labels_path, transform=None):
        self.images = read_idx(images_path)
        self.labels = read_idx(labels_path)
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image = self.images[idx]
        label = self.labels[idx]
        if self.transform:
            image = self.transform(image)
        return image, label

# กำหนด relative path ของ directory ที่เก็บไฟล์ MNIST
mnist_dir = Path(__file__).parent / 'data'

# สร้าง path สำหรับไฟล์ต่างๆ
train_images_path = os.path.join(mnist_dir, 'train-images.idx3-ubyte')
train_labels_path = os.path.join(mnist_dir, 'train-labels.idx1-ubyte')
test_images_path = os.path.join(mnist_dir, 't10k-images.idx3-ubyte')
test_labels_path = os.path.join(mnist_dir, 't10k-labels.idx1-ubyte')

# สร้าง transform สำหรับการแปลงภาพเป็น tensor
transform = transforms.Compose([transforms.ToTensor()])

# สร้าง dataset สำหรับ training และ testing
train_dataset = MNISTDataset(train_images_path, train_labels_path, transform=transform)
test_dataset = MNISTDataset(test_images_path, test_labels_path, transform=transform)

# สร้าง DataLoader สำหรับ training และ testing
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

class CustomLeNet5(nn.Module):
    def __init__(self,input_size=(1,28,28)):
        super(CustomLeNet5, self).__init__()

        self.conv1 = nn.Conv2d(in_channels=input_size[0], out_channels=6, kernel_size=5, stride=1, padding=2)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.AvgPool2d(kernel_size=2, stride=2)

        self.conv2 = nn.Conv2d(in_channels=6, out_channels=16, kernel_size=5, stride=1, padding=0)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.AvgPool2d(kernel_size=2, stride=2)

        self.flatten = nn.Flatten()

        self.fc1 = nn.Linear(self._get_input_size_fc1(input_size), 120)
        self.relu3 = nn.ReLU()

        self.fc2 = nn.Linear(120, 84)
        self.relu4 = nn.ReLU()

        self.fc3 = nn.Linear(84, 10)

    def _get_input_size_fc1(self, input_shape):
        with torch.no_grad():
            x = torch.zeros(1, *input_shape)
            x = self.conv1(x)
            x = self.relu1(x)
            x = self.pool1(x)

            x = self.conv2(x)
            x = self.relu2(x)
            x = self.pool2(x)

            x = self.flatten(x)
        return x.size(1)

    def forward(self, x):
        x = self.conv1(x)
        x = self.relu1(x)
        x = self.pool1(x)

        x = self.conv2(x)
        x = self.relu2(x)
        x = self.pool2(x)

        x = self.flatten(x)

        x = self.fc1(x)
        x = self.relu3(x)

        x = self.fc2(x)
        x = self.relu4(x)

        x = self.fc3(x)
        return x

def train_model(model, train_loader, test_loader, criterion, optimizer, epochs=25):
    training_logs = {"train_loss": [], "train_acc": [], "validate_loss": [], "validate_acc": []}
    print("-" * 80)
    for epoch in range(epochs):
        model.train()  # ตั้งค่าโมเดลให้อยู่ในโหมดการฝึก
        train_loss, correct = 0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)  # ย้ายข้อมูลไปยัง GPU

            output = model(images)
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

torch.manual_seed(12)
model = CustomLeNet5().to(device)  # ย้ายโมเดลไปยัง GPU

# Loss function and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
# optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
# optimizer = torch.optim.Adam(model.parameters(), lr=0.01, betas=(0.9, 0.999), eps=1e-08, weight_decay=1e-5)

# เรียกใช้ฟังก์ชัน train_model
model, training_logs = train_model(model, train_loader, test_loader, criterion, optimizer, epochs=25)
plot_graph(training_logs)

# สร้าง confusion matrix
def plot_confusion_matrix(model, test_loader):
    model.eval()
    y_true = []
    y_pred = []

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            y_true.extend(labels.cpu().numpy())
            y_pred.extend(predicted.cpu().numpy())

    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(cmap=plt.cm.Blues)
    plt.show()

# แสดง confusion matrix
# plot_confusion_matrix(model, test_loader)