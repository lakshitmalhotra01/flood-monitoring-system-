import numpy as np

def iou_score(pred, mask):
    intersection = np.logical_and(pred, mask)
    union = np.logical_or(pred, mask)
    return np.sum(intersection) / np.sum(union)


def dice_score(pred, mask):
    intersection = np.sum(pred * mask)
    return (2 * intersection) / (np.sum(pred) + np.sum(mask))


def accuracy(pred, mask):
    return np.mean(pred == mask)


def precision(pred, mask):
    tp = np.sum((pred == 1) & (mask == 1))
    fp = np.sum((pred == 1) & (mask == 0))
    return tp / (tp + fp + 1e-8)


def recall(pred, mask):
    tp = np.sum((pred == 1) & (mask == 1))
    fn = np.sum((pred == 0) & (mask == 1))
    return tp / (tp + fn + 1e-8)