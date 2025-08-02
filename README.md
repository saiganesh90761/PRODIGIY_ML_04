# ✋ Hand Gesture Recognition using CNN (PyTorch)

This project implements a hand gesture recognition system using a Convolutional Neural Network (CNN) in **PyTorch**. It predicts the gesture class from a grayscale image based on a trained model (`gesture_model.pth`).


## 🧠 Model Overview

- **Framework**: PyTorch
- **Input**: Grayscale hand gesture image of size `64x64`
- **Architecture**:
  - 2 Convolutional layers with ReLU and MaxPooling
  - Flatten → Fully Connected (Linear) layers
  - Dropout regularization
- **Output**: Predicted gesture label (e.g., `thumb`, `palm`, etc.)



## 📁 Folder Structure

project/
├── gesture_images/
│ ├── 01_palm/
│ ├── 02_fist/
│ ├── ...
├── gesture_model.pth # Trained PyTorch model
├── gesture_predict.py # This prediction script
├── README.md # This file




## 📸 Example Input


IMAGE_PATH = r"E:\PredictiveInventorySystem\gesture_images\05_thumb\00_frame_00_05_0001.png"
Image is loaded in grayscale

Resized to 64x64

Normalized using transforms.Normalize((0.5,), (0.5,))

🔧 How to Run
1. Install Required Packages

pip install torch torchvision numpy opencv-python scikit-learn
2. Check Your Paths
Update IMAGE_PATH to point to the image you want to predict.

Ensure gesture_model.pth is in the current directory.

The gesture_images/ folder should contain subfolders used during training (e.g., 01_palm, 02_fist).

3. Run the Script

python gesture_predict.py
Expected output:


Predicted gesture: thumb
🧪 How It Works
Load label names from subdirectories of gesture_images/ using LabelEncoder.

Load image, convert to tensor, normalize, and reshape for batch.

Load trained model and restore weights from gesture_model.pth.

Predict class using torch.argmax.

Print the gesture label from decoded label list.

🧠 Model Architecture
Conv2d(1, 32) → ReLU → MaxPool(2x2)
→ Conv2d(32, 64) → ReLU → MaxPool(2x2)
→ Flatten → Linear(64*16*16 → 128) → ReLU → Dropout
→ Linear(128 → num_classes)
💾 Notes
This script assumes the model was trained on grayscale images resized to 64×64.

The folder names in gesture_images/ should be the same as used during training for accurate label decoding.

📚 References
Dataset: Kaggle Hand Gesture Recognition Dataset

PyTorch Docs: https://pytorch.org/docs/stable/index.html

🏷️ Tags
PyTorch Gesture Recognition CNN Image Classification Computer Vision Deep Learning












