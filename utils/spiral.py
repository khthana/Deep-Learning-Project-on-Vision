import numpy as np
import torch
import matplotlib.pyplot as plt

def create_spiral_data(points, classes):
    X = np.zeros((points * classes, 2))  # data matrix (each row = single example)
    y = np.zeros(points * classes, dtype='uint8')  # class labels
    for class_number in range(classes):
        ix = range(points * class_number, points * (class_number + 1))
        r = np.linspace(0.0, 1, points)  # radius
        t = np.linspace(class_number * 4, (class_number + 1) * 4, points) + np.random.randn(points) * 0.2  # theta
        X[ix] = np.c_[r * np.sin(t), r * np.cos(t)]
        y[ix] = class_number
    return X, y

# Parameters
points = 100  # number of points per class
classes = 2  # number of classes

# Create data using numpy
X_np, y_np = create_spiral_data(points, classes)

# Convert numpy arrays to PyTorch tensors
X = torch.tensor(X_np, dtype=torch.float32)
y = torch.tensor(y_np, dtype=torch.long)

# Plot the data
plt.figure(figsize=(8, 6))
plt.scatter(X_np[:, 0], X_np[:, 1], c=y_np, s=40, cmap=plt.cm.Spectral)
plt.title('Spiral Data for Classification')
plt.xlabel('X1')
plt.ylabel('X2')
plt.show()

# Print the shapes of the tensors
print('X shape:', X.shape)
print('y shape:', y.shape)