from PIL import Image
import numpy as np
import warnings
def load_image(image_path,mode):
    with Image.open(image_path) as img:
        if mode == 'image':
            return img.convert('RGB')
        elif mode == 'mask':
            return img.convert('L')
        else:
            raise ValueError("you should choose mode in ['image' , 'mask'], the former is for the RGB image, and the latter is for the mask")

def process_mask_for_binary(mask,threshold=127):
    if isinstance(mask,Image.Image):
        mask = np.array(mask.convert('L'))
    elif isinstance(mask,np.ndarray):
        mask = mask
    else:
        raise TypeError('we just for numpy array or PIL.Image')
    if mask.dtype == np.bool_:
        mask = mask.astype(np.uint8) * 255
    else:
        mask = np.where(mask > threshold, 255, 0).astype(np.uint8)
    return Image.fromarray(mask)

def resize_image(image,max_size=512,multiple=8,resample=Image.Resampling.LANCZOS):
    if multiple <= 0 or max_size < multiple or max_size % multiple != 0:
        raise ValueError("Invalid max_size or multiple")
    height = image.height
    width = image.width
    height_is_long = False
    if height > width :
        long_edge = height
        short_edge = width
        height_is_long = True
    else:
        long_edge = width
        short_edge = height
    new_short_edge = max_size * short_edge / long_edge
    new_short_edge = max(multiple, round(new_short_edge / multiple) * multiple)

    if height_is_long:
        new_height = max_size
        new_width = new_short_edge
    else:
        new_width = max_size
        new_height = new_short_edge
    image = image.resize((new_width,new_height),resample = resample)
    return image



def check_image(image,mask):
    if not (isinstance(image,Image.Image) and isinstance(mask,Image.Image)):
        raise TypeError('Error in type of image or mask, both of them should be PIL.Image')
    if not (image.mode == 'RGB' and mask.mode == 'L'):
        raise ValueError('Error in type of image or mask, image should be in RGB mode and mask should be in L mode')
    if not image.size == mask.size :
        raise ValueError('sizes of image and mask are not consistent')

    mask_np = np.array(mask)
    values = np.unique(mask_np)
    if not np.isin(values,[0,255]).all():
        raise ValueError('values of mask are not 255 or 0,check it')
    if (values == 255).all():
        warnings.warn('you want to modify the full image?')
    if (values == 0).all():
        raise ValueError('Empty mask: no editable region detected')

    return True

def final_pair(image,mask,threshold = 127,max_size=512,multiple=8,image_resample = Image.Resampling.LANCZOS,mask_resample = Image.Resampling.NEAREST):
    image = image.convert('RGB')
    mask = process_mask_for_binary(mask,threshold)

    check_image(image,mask)

    image = resize_image(image,max_size,multiple,image_resample)
    mask = resize_image(mask,max_size,multiple,mask_resample)

    check_image(image,mask)

    return image,mask
