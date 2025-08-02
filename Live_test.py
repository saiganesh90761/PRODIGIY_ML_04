import cv2
import torch
import numpy as np
from torchvision import transforms
from model import GestureCNN  # Your model class
from dataset import HandGestureDataset  # Your dataset class to access class names

# Load class labels
dataset = HandGestureDataset('gesture_images')
class_names = dataset.class_names
num_classes = len(class_names)

# Load model
model = GestureCNN(num_classes)
model.load_state_dict(torch.load('gesture_model.pth', map_location=torch.device('cpu')))
model.eval()

# Preprocessing transform
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Grayscale(),  # Convert to single channel
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

# Start webcam
cap = cv2.VideoCapture(0)
print("🎥 Press 'q' to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Draw ROI box
    x1, y1, x2, y2 = 100, 100, 300, 300
    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
    roi = frame[y1:y2, x1:x2]

    # Preprocess ROI
    img = transform(roi).unsqueeze(0)  # Add batch dimension

    # Predict
    with torch.no_grad():
        output = model(img)
        pred = torch.argmax(output, 1).item()
        label = class_names[pred]

    # Show prediction
    cv2.putText(frame, f"Prediction: {label}", (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    
    cv2.imshow("Hand Gesture Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()


