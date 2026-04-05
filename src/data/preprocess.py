import os
import cv2
import numpy as np
from tqdm import tqdm

RAW_IMAGE_DIR = "data/raw/images"
RAW_MASK_DIR = "data/raw/masks"

PROCESSED_IMAGE_DIR = "data/processed/images"
PROCESSED_MASK_DIR = "data/processed/masks"

IMAGE_SIZE = 256


def create_folders():
    os.makedirs(PROCESSED_IMAGE_DIR, exist_ok=True)
    os.makedirs(PROCESSED_MASK_DIR, exist_ok=True)


def preprocess_images():

    image_files = os.listdir(RAW_IMAGE_DIR)

    print("Total images:", len(image_files))

    for img_name in tqdm(image_files):

        img_path = os.path.join(RAW_IMAGE_DIR, img_name)
        mask_path = os.path.join(RAW_MASK_DIR, img_name)

        image = cv2.imread(img_path)
        mask = cv2.imread(mask_path, 0)

        if image is None or mask is None:
            continue

        image = cv2.resize(image, (IMAGE_SIZE, IMAGE_SIZE))
        mask = cv2.resize(mask, (IMAGE_SIZE, IMAGE_SIZE))

        image = image / 255.0
        mask = mask / 255.0

        np.save(os.path.join(PROCESSED_IMAGE_DIR, img_name.split(".")[0] + ".npy"), image)
        np.save(os.path.join(PROCESSED_MASK_DIR, img_name.split(".")[0] + ".npy"), mask)