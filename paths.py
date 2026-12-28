from pathlib import Path

# 项目根目录
PROJECT_ROOT = Path(__file__).resolve().parent

# 模型根目录
MODELS_DIR = PROJECT_ROOT / "models"

# Stable Diffusion 1.5
SD15_MODEL_DIR = MODELS_DIR / "models--sd-legacy--stable-diffusion-v1-5" / "snapshots" / "451f4fe16113bff5a5d2269ed5ad43b0592e9a14"

# Stable Diffusion Inpainting
INPAINTING_MODEL_DIR = MODELS_DIR / "inpainting" / "models--stable-diffusion-v1-5--stable-diffusion-inpainting" / "snapshots" / "8a4288a76071f7280aedbdb3253bdb9e9d5d84bb"

# ControlNet
CONTROLNET_DIRS = {
    "Canny": MODELS_DIR / "control_v11p_sd15_canny",
    "OpenPose": MODELS_DIR / "control_v11p_sd15_openpose",
    "Depth": MODELS_DIR / "control_v11p_sd15_depth"
}

# IP-Adapter
IP_ADAPTER_DIR = MODELS_DIR / "ip_adapter"

# SAM2
SAM2_CHECKPOINT = MODELS_DIR / "sam2" / "sam2.1_hiera_tiny.pt"