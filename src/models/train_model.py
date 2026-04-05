import torch
import numpy as np
from torch.utils.data import DataLoader

from src.features.dataset import FloodDataset
from src.models.unet_model import UNet


# -------------------------------
# Device
# -------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


# -------------------------------
# Paths
# -------------------------------
IMAGE_DIR = "data/processed/images"
MASK_DIR = "data/processed/masks"


# -------------------------------
# Hyperparameters
# -------------------------------
BATCH_SIZE = 8
EPOCHS = 30
LR = 0.0003


# -------------------------------
# Dataset & Loader
# -------------------------------
dataset = FloodDataset(IMAGE_DIR, MASK_DIR)
loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)


# -------------------------------
# Model
# -------------------------------
model = UNet().to(device)


# -------------------------------
# Loss Functions
# -------------------------------
pos_weight = torch.tensor([3.0]).to(device)
criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)


def dice_loss(pred, target):
    smooth = 1e-6
    pred = torch.sigmoid(pred)
    intersection = (pred * target).sum()
    return 1 - ((2. * intersection + smooth) /
                (pred.sum() + target.sum() + smooth))


# -------------------------------
# Optimizer
# -------------------------------
optimizer = torch.optim.Adam(model.parameters(), lr=LR)


# -------------------------------
# Training Loop
# -------------------------------
losses = []

for epoch in range(EPOCHS):

    model.train()
    total_loss = 0

    for images, masks in loader:

        images = images.to(device)
        masks = masks.to(device)

        preds = model(images)

        bce = criterion(preds, masks)
        d_loss = dice_loss(preds, masks)

        loss = bce + d_loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(loader)
    losses.append(avg_loss)

    print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {avg_loss:.4f}")


# -------------------------------
# Save model
# -------------------------------
torch.save(model.state_dict(), "models/flood_unet.pth")
print("Model saved!")


# -------------------------------
# Save loss
# -------------------------------
np.save("outputs/losses.npy", np.array(losses))
print(" Loss saved!")