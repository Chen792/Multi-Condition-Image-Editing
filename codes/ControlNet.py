import torch
import cv2
from PIL import Image
import numpy as np
image = Image.open(f'F:/Astudy/python/Multi-Condition Controllable Image Editing System/data/images/vase_512.png')
img = cv2.Canny(np.array(image), threshold1=150, threshold2=250)
img = Image.fromarray(img)
img.save(f'F:/Astudy/python/Multi-Condition Controllable Image Editing System/outputs/canny_output3.png')