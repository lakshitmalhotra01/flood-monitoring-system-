import torch
import cv2
import matplotlib.pyplot as plt
import numpy as np
from src.models.unet_model import UNet
from src.evaluation.metrics import iou_score, dice_score, accuracy, precision, recall

# -------------------------------
# IoU calculation function
# -------------------------------
def calculate_iou(pred, mask):
    intersection = np.logical_and(pred, mask)
    union = np.logical_or(pred, mask)

    if np.sum(union) == 0:
        return 0

    iou = np.sum(intersection) / np.sum(union)
    return iou


# -------------------------------
# Load trained model
# -------------------------------
model = UNet()
model.load_state_dict(torch.load("models/flood_unet.pth"))
model.eval()


# -------------------------------
# Image paths
# -------------------------------
image_path = "data/raw/images/water_body_5.jpg"
mask_path = "data/raw/masks/water_body_5.jpg"


# -------------------------------
# Read image
# -------------------------------
image = cv2.imread(image_path)

if image is None:
    print("Image not found:", image_path)
    exit()

image = cv2.resize(image, (256,256))


# -------------------------------
# Read ground truth mask
# -------------------------------
mask = cv2.imread(mask_path,0)

if mask is None:
    print("Mask not found:", mask_path)
    exit()

mask = cv2.resize(mask,(256,256))

# convert mask to binary
mask = (mask > 127).astype(np.uint8)


# -------------------------------
# Prepare image for model
# -------------------------------
input_img = image / 255.0
input_img = np.transpose(input_img,(2,0,1))
input_img = torch.tensor(input_img).float().unsqueeze(0)


# -------------------------------
# Predict
# -------------------------------
with torch.no_grad():
    pred = model(input_img)

pred = pred.squeeze().numpy()
pred = (pred > 0.5).astype(np.uint8)
iou = iou_score(pred, mask)
dice = dice_score(pred, mask)
acc = accuracy(pred, mask)
prec = precision(pred, mask)
rec = recall(pred, mask)
flood_pixels = np.sum(pred == 1)
total_pixels = pred.size
# -------------------------------
# Create flood overlay
# -------------------------------

overlay = image.copy()

# color flood pixels red
overlay[pred == 1] = [255, 0, 0]

flood_percent = (flood_pixels / total_pixels) * 100

print("Flood Coverage:", flood_percent, "%")
# -------------------------------
# Estimate Flood Area
# -------------------------------

pixel_area_km2 = 0.0001  # assuming 10m × 10m per pixel

flood_area_km2 = flood_pixels * pixel_area_km2

print("Flood Area:", flood_area_km2, "km²")

# -------------------------------
# Calculate IoU
# -------------------------------
iou_score = calculate_iou(pred, mask)
print("IoU Score:", iou_score)
print("\nModel Evaluation Metrics")
print("-----------------------")
print("IoU:", iou)
print("Dice Score:", dice)
print("Accuracy:", acc)
print("Precision:", prec)
print("Recall:", rec)

# -------------------------------
# Visualization
# -------------------------------
plt.figure(figsize=(16,4))

plt.subplot(1,4,1)
plt.title("Satellite Image")
plt.imshow(cv2.cvtColor(image,cv2.COLOR_BGR2RGB))
plt.axis("off")

plt.subplot(1,4,2)
plt.title("Ground Truth Mask")
plt.imshow(mask,cmap="gray")
plt.axis("off")

plt.subplot(1,4,3)
plt.title(f"Prediction\nIoU:{iou:.2f} Dice:{dice:.2f}\nArea:{flood_area_km2:.2f} km²")
plt.imshow(pred,cmap="gray")
plt.axis("off")

plt.subplot(1,4,4)
plt.title("Flood Overlay")
plt.imshow(cv2.cvtColor(overlay,cv2.COLOR_BGR2RGB))
plt.axis("off")

plt.show()