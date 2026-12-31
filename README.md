## 运行环境与性能说明

本项目支持在消费级 GPU 上运行，采用 FP16 半精度推理与 Model CPU Offload 策略，在保留完整模型功能的同时降低 GPU 显存占用。

### 测试环境

- GPU：NVIDIA GeForce RTX 3060 Laptop（6GB VRAM）
- RAM：16GB
- 操作系统：Windows
- 生成分辨率：512 × 512
- 推理步数：30 Steps
- CFG Scale：7.5

### 推理性能

| 生成模式 | 首次推理耗时 | 后续推理耗时 |
| :---: | :---: | :---: |
| Text-to-Image | ~33s | ~14s |
| Image Inpainting | ~75s | ~9s |

### 注意事项

- 系统在启动时预加载所有模型，以避免功能切换时重复读取模型权重。
- 首次推理涉及 CUDA 算子初始化、模型预热以及 CPU/GPU 权重调度，因此耗时相对较长，后续推理速度通常会明显提升。
- 实际推理速度受 GPU 性能、可用显存、系统内存及控制条件数量影响。
- 在资源有限的设备上，建议关闭其他高内存、高显存占用的程序，以保证推理稳定性。

以上耗时为本地设备的实测参考值，不代表固定性能。

## 运行案例：

### 文生图

| prompt | negative prompt | 生成图 |
|:---:|:---:|:---:|
| An elegant white porcelain vase with delicate floral patterns, sitting on a wooden table, soft natural lighting, realistic photography, highly detailed | blurry, low quality, distorted shape, broken vase, messy patterns, watermark, text | <img width="512" height="512" alt="image" src="https://github.com/user-attachments/assets/8f39be9d-bcf3-474c-a70d-dee6ed491117" />|

### 图生图

整体风格变为奇幻史诗风格

|原图|prompt|生成图|
|:---:|:---:|:---:|
|<img width="443" height="437" alt="image" src="https://github.com/user-attachments/assets/b43787a5-58de-4dbd-bbf5-add56f04e165" />|A celestial knight riding a magnificent mythical white horse through a colorful cosmic nebula, glowing stars, magical golden armor, epic fantasy art, dramatic lighting|<img width="512" height="504" alt="image" src="https://github.com/user-attachments/assets/035a4201-ff6e-4287-aa30-c8a2e2058a25" />|


#### SAM2.1分割编辑区域+inpainting修改

将白马变成机械战马

|原图|分割图|prompt|生成图|
|:---:|:---:|:---:|:---:|
|<img width="443" height="437" alt="image" src="https://github.com/user-attachments/assets/b43787a5-58de-4dbd-bbf5-add56f04e165" />|<img width="443" height="437" alt="image" src="https://github.com/user-attachments/assets/caec3fcf-5574-4d92-bc04-c7179add9ede" />|A futuristic robotic horse with silver metallic armor, intricate mechanical joints, glowing blue neon lights, cyberpunk design, realistic metal texture, cinematic lighting|<img width="512" height="504" alt="image" src="https://github.com/user-attachments/assets/aa3f4801-38c2-43ba-a8a8-dc0c1a73e68e" />|

#### ControlNet 提供参考

|原图|参考图|分割图|prompt|生成图|
|:---:|:---:|:---:|:---:|:---:|
|<img width="443" height="437" alt="image" src="https://github.com/user-attachments/assets/b58e1311-d54d-4ce1-8f9c-2052358445e3" />|<img width="512" height="512" alt="astronaut_openpose_waving" src="https://github.com/user-attachments/assets/ae6e77f2-b8da-4e78-b4c4-2205c82fb086" /> | <img width="443" height="437" alt="image" src="https://github.com/user-attachments/assets/38b1eda6-1d2e-4999-9710-dd571b3cddbf" /> | An astronaut riding a white horse in outer space, raising one arm and waving, holding the reins with the other hand, detailed white spacesuit, starry universe, realistic photography | <img width="512" height="504" alt="image" src="https://github.com/user-attachments/assets/23fd9b09-a89b-4461-bcb2-9afa87bd93b4" />
