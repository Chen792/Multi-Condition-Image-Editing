import torch.nn as nn
import torch
import cv2
import numpy as np
from PIL import Image
def dilate_mask(mask, kernel_size = 3, iteration = 1):
    if isinstance(kernel_size,int):
        kh,kw = (kernel_size, kernel_size)
    else:
        kh,kw = kernel_size
    if kh <= 0 or kh % 2 == 0 or kw <= 0 or kw % 2 == 0:
        raise ValueError("kernel_size must be a positive odd integer")
    if iteration < 0:
        raise ValueError("iteration must be non-negative")
    mask = np.asarray(mask)
    mask = (mask > 0).astype(np.float32)
    padding = (kh //2 , kw //2)
    mask = torch.tensor(mask, dtype = torch.float32)
    mask = mask.unsqueeze(0)
    mask = mask.unsqueeze(0)
    dilate = nn.MaxPool2d(kernel_size = (kh,kw), padding = padding, stride = 1)
    for i in range(iteration):
        mask = dilate(mask)
    mask = mask.squeeze(0).squeeze(0)
    mask = mask.cpu().numpy().astype(dtype = bool)
    return mask

def erode_mask(mask, kernel_size = 3, iteration = 1):
    if isinstance(kernel_size,int):
        kh,kw = (kernel_size, kernel_size)
    else:
        kh,kw = kernel_size
    if kh <= 0 or kh % 2 == 0 or kw <= 0 or kw % 2 == 0:
        raise ValueError("kernel_size must be a positive odd integer")
    if iteration < 0:
        raise ValueError("iteration must be non-negative")
    mask = np.asarray(mask)
    mask = (mask > 0).astype(np.float32)
    padding = (kh //2 , kw //2)
    mask = torch.tensor(mask, dtype = torch.float32)
    mask = mask.unsqueeze(0)
    mask = mask.unsqueeze(0)
    erode = nn.MaxPool2d(kernel_size = (kh,kw), padding = padding, stride = 1)
    for i in range(iteration):
        mask = -erode(-mask)
    mask = mask.squeeze(0).squeeze(0)
    mask = mask.cpu().numpy().astype(dtype = bool)
    return mask

def feather_mask(mask, kernel_size = 15, iteration = 1, sigmaX = 0, sigmaY = 0):
    if isinstance(kernel_size,int):
        kh,kw = (kernel_size, kernel_size)
    else:
        kh,kw = kernel_size
    if kh <= 0 or kh % 2 == 0 or kw <= 0 or kw % 2 == 0:
        raise ValueError("kernel_size must be a positive odd integer")
    if iteration < 0:
        raise ValueError("iteration must be non-negative")

    mask = np.asarray(mask, dtype=np.float32)
    for i in range(iteration):
        mask = cv2.GaussianBlur(mask, (kw,kh), sigmaX, sigmaY=sigmaY)
    return mask

def overlay_mask(image, mask, color=(0, 255, 255), alpha=0.4):
    image_array = np.array(image.convert('RGB')).astype(np.float32)
    mask_array = np.asarray(mask, dtype=np.float32)

    if mask_array.shape != image_array.shape[:2]:
        raise ValueError("Mask shape does not match image size")

    if mask_array.max() > 1.0:
        mask_array = mask_array / 255.0

    mask_array = np.clip(mask_array, 0.0, 1.0)

    overlay = image_array.copy()
    color_array = np.array(color, dtype=np.float32)

    alpha_map = (mask_array * alpha)[..., None]

    overlay = (1 - alpha_map) * image_array + alpha_map * color_array

    return Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8))