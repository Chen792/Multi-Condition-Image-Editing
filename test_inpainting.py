import time
import torch
from diffusers import StableDiffusionInpaintPipeline
from PIL import Image

MODEL = r"F:/Astudy/python/Multi-Condition Controllable Image Editing System/models/inpainting/models--stable-diffusion-v1-5--stable-diffusion-inpainting/snapshots/8a4288a76071f7280aedbdb3253bdb9e9d5d84bb"
# ↑ 如果你编辑系统用的是 inpainting 版权重（如 runwayml/stable-diffusion-inpainting），把路径换成那个

PROMPT = "vase"     # 换成你常用的测试 prompt
init_img = Image.open("F:/Astudy/python/Multi-Condition Controllable Image Editing System/data/images/vase_512.png").convert("RGB").resize((512, 512))
mask_img = Image.open("F:/Astudy/python/Multi-Condition Controllable Image Editing System/data/masks/vase_512.png").convert("RGB").resize((512, 512))  # 全黑+白色涂抹区域

def mb(x):
    return round(x / 1024**2, 1)

# ---------- 实验 1：不加 offload ----------
pipe = StableDiffusionInpaintPipeline.from_pretrained(MODEL, dtype=torch.float16, variant='fp16', use_safetensors=True, local_files_only=True).to("cuda")
print("[无offload] 加载后 reserved:", mb(torch.cuda.memory_reserved()), "MB")

torch.cuda.reset_peak_memory_stats()   # 清空峰值统计，只记推理这一段
t0 = time.time()
try:
    img = pipe(prompt=PROMPT, image=init_img, mask_image=mask_img,
                num_inference_steps=30, guidance_scale=7.5).images[0]
    torch.cuda.synchronize()           # 等 GPU 跑完再计时
    print("[无offload] 推理成功 | 峰值 reserved:", mb(torch.cuda.max_memory_reserved()),
        "MB | 峰值 allocated:", mb(torch.cuda.max_memory_allocated()), "MB | 耗时:", round(time.time()-t0, 1), "s")
except torch.cuda.OutOfMemoryError:
    torch.cuda.synchronize()
    print("[无offload] OOM！ | 峰值 reserved:", mb(torch.cuda.max_memory_reserved()), "MB")

del pipe
torch.cuda.empty_cache()               # 清缓存，两个实验互不污染

# ---------- 实验 2：加 CPU Offload ----------
pipe = StableDiffusionInpaintPipeline.from_pretrained(MODEL, dtype=torch.float16, variant='fp16', use_safetensors=True, local_files_only=True)
pipe.enable_model_cpu_offload()
print("[offload] 加载后 reserved:", mb(torch.cuda.memory_reserved()), "MB")

torch.cuda.reset_peak_memory_stats()
t0 = time.time()
img = pipe(prompt=PROMPT, image=init_img, mask_image=mask_img,
            num_inference_steps=30, guidance_scale=7.5).images[0]
torch.cuda.synchronize()
print("[offload] 推理成功 | 峰值 reserved:", mb(torch.cuda.max_memory_reserved()),
    "MB | 峰值 allocated:", mb(torch.cuda.max_memory_allocated()), "MB | 耗时:", round(time.time()-t0, 1), "s")
img.save("offload_result.png")