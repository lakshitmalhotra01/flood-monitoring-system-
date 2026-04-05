import os
import numpy as np
import torch
from torch.utils.data import Dataset
import random


class FloodDataset(Dataset):

    def __init__(self, image_dir, mask_dir):

        self.image_dir = image_dir
        self.mask_dir = mask_dir

        # IMPORTANT: sort to match images & masks correctly
        self.images = sorted(os.listdir(image_dir))

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):

        img_name = self.images[idx]

        image_path = os.path.join(self.image_dir, img_name)
        mask_path = os.path.join(self.mask_dir, img_name)

        image = np.load(image_path)
        mask = np.load(mask_path)

        # -------------------------------
        # Normalize image (VERY IMPORTANT)
        # -------------------------------
        image = image / 255.0

        # -------------------------------
        # Ensure mask is binary (0 or 1)
        # -------------------------------
        mask = (mask > 0).astype(np.float32)

        # -------------------------------
        # Data Augmentation (boost accuracy)
        # -------------------------------
        if random.random() > 0.5:
            image = np.fliplr(image).copy()
            mask = np.fliplr(mask).copy()

        if random.random() > 0.5:
            image = np.flipud(image).copy()
            mask = np.flipud(mask).copy()
        # -------------------------------
        # Convert to tensor
        # -------------------------------
        image = torch.tensor(image).permute(2, 0, 1).float()
        mask = torch.tensor(mask).unsqueeze(0).float()

        return image, mask