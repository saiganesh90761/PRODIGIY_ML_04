import os
import cv2
import torch
from torch.utils.data import Dataset
from sklearn.preprocessing import LabelEncoder
from torchvision import transforms

class HandGestureDataset(Dataset):
    def __init__(self, root_dir, img_size=(64, 64), transform=None):
        self.images = []
        self.labels = []
        self.transform = transform
        self.img_size = img_size
        self.class_names = os.listdir(root_dir)
        self.encoder = LabelEncoder()
        self.encoder.fit(self.class_names)

        for label in self.class_names:
            folder_path = os.path.join(root_dir, label)
            if not os.path.isdir(folder_path):
                continue
            for file in os.listdir(folder_path):
                img_path = os.path.join(folder_path, file)
                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                if img is not None:
                    img = cv2.resize(img, self.img_size)
                    self.images.append(img)
                    self.labels.append(label)

        self.labels = self.encoder.transform(self.labels)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img = self.images[idx]
        label = self.labels[idx]
        if self.transform:
            img = self.transform(img)
        else:
            img = transforms.ToTensor()(img)
        return img, label
