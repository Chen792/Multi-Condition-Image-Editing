import torch

# model
MODEL_ID = "stable-diffusion-v1-5/stable-diffusion-inpainting"

# local cache / model path
MODEL_CACHE_DIR = r"F:/Astudy/python/stable_diffusion/inpainting"

# precision
DTYPE = torch.float16

# image size
WIDTH = 512
HEIGHT = 512

# inference
NUM_INFERENCE_STEPS = 20
GUIDANCE_SCALE = 8.0
STRENGTH = 0.99
SEED = 42
NUM_IMAGES_PER_PROMPT = 1

# memory optimization
USE_MODEL_CPU_OFFLOAD = True
USE_SEQUENTIAL_CPU_OFFLOAD = False