import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from pathlib import Path

# ตรวจสอบการใช้ CUDA
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Data loading and preprocessing
transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])

data_dir = Path(__file__).parent / 'data'
train_set = datasets.FashionMNIST(root=data_dir, train=True, download=True, transform=transform)
test_set = datasets.FashionMNIST(root=data_dir, train=False, download=True, transform=transform)

train_loader = DataLoader(train_set, batch_size=32, shuffle=True)
test_loader = DataLoader(test_set, batch_size=32, shuffle=False)

# Model definition
class FashionMNISTModel(nn.Module):
    def __init__(self):
        super(FashionMNISTModel, self).__init__()
        self.conv1 = nn.Conv2d(1, 64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)
        self.softmax = nn.Softmax(dim=1)
        self.dropout = nn.Dropout(p=0.2)  

    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.dropout(x)  
        x = self.pool(torch.relu(self.conv2(x)))
        x = self.dropout(x)  
        x = x.view(-1, 64 * 7 * 7)  # Flatten
        x = torch.relu(self.fc1(x))
        x = self.dropout(x)  
        x = self.fc2(x)
        self.softmax = nn.Softmax(dim=1)
        return x

def train_model(model, train_loader, test_loader, criterion, optimizer, epochs=50):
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

torch.manual_seed(42)
model = FashionMNISTModel().to(device)  # ย้ายโมเดลไปยัง GPU

# Loss function and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
# optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

# เรียกใช้ฟังก์ชัน train_model
model, training_logs = train_model(model, train_loader, test_loader, criterion, optimizer, epochs=50)
plot_graph(training_logs)
