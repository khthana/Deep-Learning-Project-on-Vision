# Deep Learning Project on Vision

โปรเจกต์นี้เป็นการทดลองเขียน Deep Learning สำหรับงาน Computer Vision เพื่อศึกษาการทำงานของ algorithm และ architecture ต่างๆ โดยใช้ dataset หลายชุดเป็นตัวทดสอบ

---

## Dataset ที่ใช้

| Dataset | รายละเอียด | จำนวน |
|---------|-----------|--------|
| **CIFAR-10** | รูปภาพ 10 class (เครื่องบิน, รถยนต์, นก, แมว ฯลฯ) ขนาด 32×32 px | 60,000 รูป |
| **MNIST** | ตัวเลขลายมือเขียน 0–9 ขนาด 28×28 px | 70,000 รูป |
| **Fashion MNIST** | เสื้อผ้าและเครื่องประดับ 10 class ขนาด 28×28 px | 70,000 รูป |
| **Horse or Human** | รูปม้ากับมนุษย์สำหรับ binary classification | ~1,283 รูป (train+test) |

Dataset จาก torchvision จะถูก download อัตโนมัติเมื่อรัน script ครั้งแรก

---

## โครงสร้างโปรเจกต์

```
Deep-Learning-Project-on-Vision/
│
├── CIFAR-10/               ← ทดลอง model หลายตัวกับ CIFAR-10
│   ├── AlexNet/            alexnet_original (85%), v1–v4 (80–89%)
│   ├── DenseNet/
│   ├── Inception/          89%
│   ├── LeNet/              original, modified (64%)
│   ├── MobileNet/          v1 (90%), v2, v3
│   ├── ResNet/
│   └── VGG16/              87%
│
├── MNIST/                  ← CNN และ LeNet บน MNIST
│   ├── data/               raw binary files
│   ├── mnist_cnn.py
│   ├── mnist_lenet.py
│   └── results/
│
├── Fashion_MNIST/          ← FC network และ CNN บน Fashion MNIST
│   ├── fashion_mnist_basic.py       FC (128→10)
│   ├── fashion_mnist_add_layer.py   FC หลาย layer
│   ├── fashion_mnist_cnn.py         CNN + dropout
│   └── results/
│
├── Horse_or_Human/         ← Binary classification: ม้า vs มนุษย์
│   ├── data/train/
│   ├── data/test/
│   ├── cnn_32_64_128.py
│   ├── cnn_16_32_64.py
│   ├── transfer_inceptionv3.py      Transfer learning
│   └── results/
│
├── utils/
│   └── spiral.py           สร้าง spiral dataset สำหรับทดสอบ classifier
│
├── requirements.txt
└── pyproject.toml
```

---

## Model ที่ทดลอง

### CIFAR-10

| Model | Accuracy | หมายเหตุ |
|-------|----------|---------|
| AlexNet (original) | 85% | |
| AlexNet v1 | 80% | |
| AlexNet v2 | 84% | เพิ่ม Dropout ใน FC layer |
| AlexNet v3 | 89% | เพิ่ม Data Augmentation |
| AlexNet v4 | 89% | ปรับปรุง architecture |
| LeNet (original) | — | |
| LeNet (modified) | 64% | |
| VGG16 | 87% | |
| Inception | 89% | |
| MobileNet v1 | 90% | |
| MobileNet v2 | — | |
| MobileNet v3 | — | |
| DenseNet | — | |
| ResNet | — | |

### Horse or Human

| Model | หมายเหตุ |
|-------|---------|
| CNN (32→64→128) | Custom CNN |
| CNN (16→32→64) | Custom CNN ขนาดเล็กกว่า |
| Transfer InceptionV3 | Fine-tuning บน pretrained model |

---

## การติดตั้ง

ใช้ [uv](https://github.com/astral-sh/uv) เป็น package manager

```bash
uv sync
```

> **GPU (NVIDIA):** pyproject.toml ตั้งค่า PyTorch CUDA 12.6 ไว้แล้ว uv sync จะติดตั้ง CUDA version ให้อัตโนมัติ

---

## การรัน

รันแต่ละ script ตรงๆ ได้เลย เช่น:

```bash
python CIFAR-10/AlexNet/alexnet_v4_improved_89pct.py
python MNIST/mnist_cnn.py
python Fashion_MNIST/fashion_mnist_cnn.py
python Horse_or_Human/transfer_inceptionv3.py
```

Dataset จะ download เข้า `data/` ใน folder ของแต่ละ script อัตโนมัติ

---

## เทคโนโลยีที่ใช้

- Python 3.14
- PyTorch + torchvision
- NumPy, Matplotlib
- Pillow, scikit-learn
