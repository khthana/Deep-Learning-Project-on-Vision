import numpy as np
import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import Dataset, DataLoader, SubsetRandomSampler
import matplotlib.pyplot as plt
import time
from collections import OrderedDict
from typing import Callable, List, Optional, Union, Tuple
from pathlib import Path

t0_global = time.time()

# --- Helper Functions and Custom Modules for MobileNetV3 ---

def _make_divisible(v: float, divisor: int, min_value: Optional[int] = None) -> int:
    """
    Ensures that all layers have a channel number that is divisible by 8.
    Taken from torchvision.
    """
    if min_value is None:
        min_value = divisor
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
    if new_v < 0.9 * v: # Make sure that round down does not go down by more than 10%.
        new_v += divisor
    return new_v

class HSwish(nn.Module):
    """Hard Swish activation function."""
    def __init__(self, inplace: bool = True):
        super().__init__()
        # Using nn.ReLU6 for the basis of h-swish
        self.relu6 = nn.ReLU6(inplace=inplace)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.relu6(x + 3) / 6

class HSigmoid(nn.Module):
    """Hard Sigmoid activation function."""
    def __init__(self, inplace: bool = True):
        super().__init__()
        # Using nn.ReLU6 for the basis of h-sigmoid
        self.relu6 = nn.ReLU6(inplace=inplace)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu6(x + 3) / 6

def get_activation_layer(name: str, inplace: bool = True) -> nn.Module:
    """Returns the specified activation layer."""
    if name == "RE":
        return nn.ReLU(inplace=inplace)
    elif name == "HS":
        # For older PyTorch, use custom HSwish. Newer versions have nn.Hardswish()
        return HSwish(inplace=inplace)
    else:
        raise ValueError(f"Unsupported activation function: {name}")

class SELayer(nn.Module):
    """Squeeze-and-Excite layer."""
    def __init__(self, 
                 in_channels: int, 
                 reduction_channels: int, 
                 scale_activation: Callable[..., nn.Module] = HSigmoid):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(in_channels, reduction_channels, kernel_size=1, bias=True),
            nn.ReLU(inplace=True), # ReLU for the first FC's activation
            nn.Conv2d(reduction_channels, in_channels, kernel_size=1, bias=True),
            scale_activation(inplace=True) # Typically H-Sigmoid for SE in MobileNetV3
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = self.avg_pool(x)
        scale = self.fc(scale)
        return x * scale

class ConvBNActivation(nn.Sequential):
    """Convolution-BatchNorm-Activation block."""
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int,
        activation_name: str,
        groups: int = 1,
        padding: Optional[int] = None,
        dilation: int = 1,
        norm_layer: Optional[Callable[..., nn.Module]] = nn.BatchNorm2d,
    ):
        if padding is None:
            padding = (kernel_size - 1) // 2 * dilation
        if norm_layer is None: # Should not happen if default is nn.BatchNorm2d
            norm_layer = nn.BatchNorm2d
        
        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, 
                      dilation=dilation, groups=groups, bias=False), # Bias is False because BN follows
            norm_layer(out_channels),
            get_activation_layer(activation_name, inplace=True)
        ]
        super().__init__(*layers)
        self.out_channels = out_channels

class BottleneckV3(nn.Module):
    """MobileNetV3 Bottleneck block."""
    def __init__(
        self,
        in_channels: int,
        kernel_size: int,
        expanded_channels: int,
        out_channels: int,
        use_se: bool,
        activation: str, # "RE" or "HS"
        stride: int,
        # width_mult is not directly used here for SE reduction calculation,
        # as expanded_channels are already width_mult adjusted.
        # It could be passed if SE reduction factor needs to be dynamic beyond typical 1/4.
    ):
        super().__init__()
        self.use_res_connect = stride == 1 and in_channels == out_channels
        
        layers: List[nn.Module] = []
        
        # Expansion phase (Pointwise)
        # This layer is always present in MobileNetV3 bottlenecks.
        layers.append(ConvBNActivation(in_channels, expanded_channels, kernel_size=1, stride=1, activation_name=activation))
        
        # Depthwise convolution
        layers.append(ConvBNActivation(expanded_channels, expanded_channels, kernel_size=kernel_size, stride=stride, 
                                       activation_name=activation, groups=expanded_channels))
        
        # Squeeze-and-Excite layer
        if use_se:
            # Standard SE reduction is 1/4 of the expanded channels.
            # _make_divisible ensures it's a multiple of 8, min 8.
            reduction_c = _make_divisible(expanded_channels // 4, 8) 
            layers.append(SELayer(expanded_channels, reduction_c))
            
        # Projection phase (Pointwise, linear output)
        layers.append(nn.Conv2d(expanded_channels, out_channels, kernel_size=1, stride=1, bias=False))
        layers.append(nn.BatchNorm2d(out_channels))
        # No activation after the final projection's BatchNorm in the main path.

        self.block = nn.Sequential(*layers)
        self.out_channels = out_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        result = self.block(x)
        if self.use_res_connect:
            result += x
        return result

# MobileNetV3-Large Configuration (derived from typical structures)
# Format: [kernel_size, expanded_channels_abs, out_channels_abs, use_SE, activation_type, stride]
mobilenet_v3_large_config = [
    # k, exp_c_abs, out_c_abs, SE, NL, s
    [3, 16,  16,  False, "RE", 1],
    [3, 64,  24,  False, "RE", 2],
    [3, 72,  24,  False, "RE", 1],
    [5, 72,  40,  True,  "RE", 2], # First SE block
    [5, 120, 40,  True,  "RE", 1],
    [5, 120, 40,  True,  "RE", 1],
    [3, 240, 80,  False, "HS", 2], # Switch to HardSwish
    [3, 200, 80,  False, "HS", 1],
    [3, 184, 80,  False, "HS", 1],
    [3, 184, 80,  False, "HS", 1],
    [3, 480, 112, True,  "HS", 1],
    [3, 672, 112, True,  "HS", 1],
    [5, 672, 160, True,  "HS", 2],
    [5, 960, 160, True,  "HS", 1],
    [5, 960, 160, True,  "HS", 1],
]

class MobileNetV3(nn.Module):
    """MobileNetV3 model class."""
    def __init__(self, 
                 config_list: List[List[Union[int, bool, str]]],
                 in_channels: int = 3, 
                 num_classes: int = 10, 
                 width_multiplier: float = 1.0,
                 dropout_rate: float = 0.2):
        super().__init__()
        
        # Initial convolution layer
        # Apply width multiplier to the first convolution's output channels
        first_conv_out_channels = _make_divisible(16 * width_multiplier, 8)
        self.conv1 = ConvBNActivation(in_channels, first_conv_out_channels, kernel_size=3, stride=2, activation_name="HS")
        
        current_channels = first_conv_out_channels
        
        # Construct bottleneck layers
        bneck_layers = []
        for k, exp_c_abs, out_c_abs, se, nl, s in config_list:
            # Apply width multiplier to expanded and output channels for each block
            expanded_channels = _make_divisible(exp_c_abs * width_multiplier, 8)
            output_channels = _make_divisible(out_c_abs * width_multiplier, 8)
            bneck_layers.append(BottleneckV3(current_channels, k, expanded_channels, output_channels, se, nl, s))
            current_channels = output_channels
        self.bottlenecks = nn.Sequential(*bneck_layers)
        
        # Final layers before classifier
        # This is the 1x1 conv after the last bottleneck, before pooling.
        # Its input is `current_channels` (e.g., 160 for V3-Large base).
        # Its output is `last_point_channels` (e.g., 960 for V3-Large base).
        # The `config_list[-1][1]` is `exp_c_abs` for the last block configuration.
        last_block_exp_abs = config_list[-1][1] # e.g., 960 for V3-Large's last block's exp_c
        last_point_channels = _make_divisible(last_block_exp_abs * width_multiplier, 8)
        
        self.final_conv1 = ConvBNActivation(current_channels, last_point_channels, kernel_size=1, stride=1, activation_name="HS")
        
        self.avgpool = nn.AdaptiveAvgPool2d(output_size=(1,1))
        
        # Classifier head
        # Input to classifier is `last_point_channels` (e.g., 960)
        # Output of first classifier Conv2d is `classifier_hidden_dim` (e.g., 1280)
        classifier_hidden_dim = _make_divisible(1280 * width_multiplier, 8) if width_multiplier > 0.4 else 1280 # Avoid too small hidden dim

        self.classifier = nn.Sequential(
            nn.Conv2d(last_point_channels, classifier_hidden_dim, kernel_size=1, bias=True),
            get_activation_layer("HS", inplace=True),
            # Dropout is typically applied before the final linear layer.
            # nn.Dropout2d is for spatial dropout. Here, features are 1x1 spatially.
            # nn.Dropout will zero out entire channels if input is (N,C,1,1).
            nn.Dropout(p=dropout_rate, inplace=True), 
            nn.Conv2d(classifier_hidden_dim, num_classes, kernel_size=1, bias=True)
        )

        # Initialize weights
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu") # or "leaky_relu"
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            # Linear layers are not directly used in this Conv2d-based classifier head
            # else if isinstance(m, nn.Linear):
            #     nn.init.normal_(m.weight, 0, 0.01)
            #     nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.bottlenecks(x)
        x = self.final_conv1(x) 
        x = self.avgpool(x)
        x = self.classifier(x)
        x = torch.flatten(x, 1) # Flatten to [batch_size, num_classes]
        return x

# --- Original User's Code for Data Loading, Training, and Plotting ---
# (Slight modifications for clarity or minor improvements if any)

# Define relevant variables for the ML task
batch_size = 16
num_classes = 10
learning_rate = 0.001
num_epochs = 40 # User's original num_epochs

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

class CIFAR10Dataset(Dataset):
    def __init__(self, data_dir, train=True, augment=False, valid_size=0.1, random_seed=42):
        self.data_dir = data_dir
        self.train = train
        self.augment = augment
        self.valid_size = valid_size
        self.random_seed = random_seed

        self.normalize = transforms.Normalize(
            mean=[0.4914, 0.4822, 0.4465], # CIFAR-10 mean
            std=[0.2023, 0.1994, 0.2010],  # CIFAR-10 std
        )

        # Transforms are adjusted for MobileNet input size (224x224)
        if self.train:
            if self.augment:
                self.transform = transforms.Compose([
                    transforms.RandomCrop(32, padding=4),
                    transforms.RandomHorizontalFlip(),
                    transforms.RandomRotation(15),
                    transforms.Resize((224, 224)), # Resize to MobileNet's expected input
                    transforms.ToTensor(),
                    self.normalize,
                ])
            else: # Training without augmentation
                self.transform = transforms.Compose([
                    transforms.Resize((224, 224)),
                    transforms.ToTensor(),
                    self.normalize,
                ])
        else: # Test/Validation transform
            self.transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                self.normalize,
            ])

        self.dataset = datasets.CIFAR10(
            root=self.data_dir, train=self.train,
            download=True, transform=self.transform,
        )

        if self.train and self.valid_size > 0: # Create validation split only if train and valid_size > 0
            num_train_val = len(self.dataset)
            indices = list(range(num_train_val))
            split = int(np.floor(self.valid_size * num_train_val))
            
            np.random.seed(self.random_seed)
            np.random.shuffle(indices)
            
            self.train_idx, self.valid_idx = indices[split:], indices[:split]
        elif self.train: # No validation split from this dataset object
             self.train_idx = list(range(len(self.dataset)))
             self.valid_idx = [] # No validation samples from this instance
        # For test dataset, no samplers needed typically from this class

    def __len__(self):
        # This length should reflect the number of items this Dataset instance will serve.
        # If used with specific samplers, the DataLoader will care about the sampler length.
        # For simplicity, return full dataset length. Samplers manage subsets.
        return len(self.dataset)

    def __getitem__(self, idx):
        return self.dataset[idx]

    # Sampler methods are good if the Dataset instance holds all train+validation data
    def get_train_sampler(self):
        if hasattr(self, 'train_idx'):
            return SubsetRandomSampler(self.train_idx)
        return None # Or handle as error if called inappropriately

    def get_valid_sampler(self):
        if hasattr(self, 'valid_idx') and self.valid_idx:
            return SubsetRandomSampler(self.valid_idx)
        return None

def get_data_loaders(data_dir, batch_size, augment=False, valid_size=0.1, random_seed=42):
    train_dataset = CIFAR10Dataset(data_dir, train=True, augment=augment, valid_size=valid_size, random_seed=random_seed)
    test_dataset = CIFAR10Dataset(data_dir, train=False)

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, sampler=train_dataset.get_train_sampler()
    )

    valid_loader = DataLoader(
        train_dataset, batch_size=batch_size, sampler=train_dataset.get_valid_sampler()
    )

    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=True
    )

    return train_loader, valid_loader, test_loader

# Usage:
train_loader, valid_loader, test_loader = get_data_loaders(
    data_dir=Path(__file__).parent / 'data',
    batch_size=batch_size,
    augment=True,
    random_seed=42
)

# Instantiate MobileNetV3-Large model
print("Initializing MobileNetV3-Large model...")
model = MobileNetV3(config_list=mobilenet_v3_large_config, 
                    num_classes=num_classes, 
                    width_multiplier=1.0, # Standard MobileNetV3-Large. Can be 0.75, 0.5, etc.
                    dropout_rate=0.2).to(device)
print("MobileNetV3 model initialized.")

# --- Training and Evaluation Functions (from user, unchanged) ---
def train_model(model, train_loader, valid_loader, criterion, optimizer, epochs=20, device='cuda'):
    training_logs = {
        "train_loss": [], "train_acc": [], "validate_loss": [], "validate_acc": []
    }
    print(f"\nStarting training for {epochs} epochs on {device}...")
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
        
        train_loss = running_loss / len(train_loader)
        train_accuracy = 100 * correct / total
        training_logs["train_loss"].append(train_loss)
        training_logs["train_acc"].append(train_accuracy)
        
        # Validation phase (if valid_loader exists)
        if valid_loader:
            model.eval()
            val_running_loss = 0.0
            val_correct = 0
            val_total = 0
            with torch.no_grad():
                for images, labels in valid_loader:
                    images, labels = images.to(device), labels.to(device)
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                    val_running_loss += loss.item()
                    _, predicted = torch.max(outputs.data, 1)
                    val_total += labels.size(0)
                    val_correct += (predicted == labels).sum().item()
            
            valid_loss = val_running_loss / len(valid_loader)
            valid_accuracy = 100 * val_correct / val_total
            training_logs["validate_loss"].append(valid_loss)
            training_logs["validate_acc"].append(valid_accuracy)
            
            print(f'Epoch [{epoch+1}/{epochs}] :: Train Loss: {train_loss:.4f}, Train Acc: {train_accuracy:.2f}% :: Valid Loss: {valid_loss:.4f}, Valid Acc: {valid_accuracy:.2f}%')
        else: # No validation
            training_logs["validate_loss"].append(float('nan')) # Placeholder
            training_logs["validate_acc"].append(float('nan'))  # Placeholder
            print(f'Epoch [{epoch+1}/{epochs}] :: Train Loss: {train_loss:.4f}, Train Acc: {train_accuracy:.2f}%')
        print('-' * 80)
    
    print("Training finished.")
    return training_logs

def plot_graph(training_logs):
    epochs = len(training_logs["train_loss"])
    epochs_range = range(1, epochs + 1)

    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, training_logs["train_loss"], label='Train Loss')
    if any(not np.isnan(x) for x in training_logs["validate_loss"]): # Plot if not all NaN
        plt.plot(epochs_range, training_logs["validate_loss"], label='Valid Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.title('Loss vs Epochs')

    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, training_logs["train_acc"], label='Train Accuracy')
    if any(not np.isnan(x) for x in training_logs["validate_acc"]): # Plot if not all NaN
        plt.plot(epochs_range, training_logs["validate_acc"], label='Valid Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    plt.title('Accuracy vs Epochs')

    plt.tight_layout()
    plt.show()

def test_model(model, test_loader, criterion, device='cuda'):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    print(f"\nStarting testing on {device}...")
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    test_loss = running_loss / len(test_loader)
    test_accuracy = 100 * correct / total
    
    print(f'Test Loss: {test_loss:.4f}, Test Accuracy: {test_accuracy:.2f}%')
    print("Testing finished.")
    return test_loss, test_accuracy

# Criterion and Optimizer (using user's AdamW preference)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, betas=(0.9, 0.999), eps=1e-08, weight_decay=1e-5)

# --- Run Training and Testing ---
# Check if data loaders are empty (can happen if dataset download failed or path is wrong)
if not train_loader or not test_loader: # valid_loader can be None
    print("Error: Train or Test data loader is empty. Check dataset path and download.")
else:
    print(f"Train loader effective size: {len(train_loader.sampler) if train_loader.sampler else len(train_loader.dataset)}")
    if valid_loader:
        print(f"Validation loader effective size: {len(valid_loader.sampler)}")
    print(f"Test loader size: {len(test_loader.dataset)}")

    training_logs = train_model(model, train_loader, valid_loader, criterion, optimizer, epochs=num_epochs, device=device)
    
    elapsed_time = time.time() - t0_global
    print(f"\nTotal script time (including setup and training): {elapsed_time:.2f} seconds")

    if test_loader:
        test_loss, test_accuracy = test_model(model, test_loader, criterion, device=device)

    plot_graph(training_logs)