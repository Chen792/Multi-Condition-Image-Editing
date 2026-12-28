from diffusers import StableDiffusionControlNetInpaintPipeline,StableDiffusionInpaintPipeline
import torch
import os
from PIL import Image
import time
from paths import IP_ADAPTER_DIR, INPAINTING_MODEL_DIR

class InpaintingModel:
    def __init__(self, model_path=None):
        self.pipeline = None
        self.path = str(model_path or INPAINTING_MODEL_DIR)
        self.has_control = False
        self.has_refer = False

    def load_model(self,device,has_control=False, has_refer=False, controlnet_model=None):
        if has_control:
            if controlnet_model is None:
                raise ValueError('模型加载错误')
            self.pipeline = StableDiffusionControlNetInpaintPipeline.from_pretrained(self.path,controlnet = controlnet_model, dtype = torch.float16, variant='fp16', use_safetensors = True, local_files_only = True)
        else:
            self.pipeline = StableDiffusionInpaintPipeline.from_pretrained(self.path,dtype = torch.float16, variant='fp16', use_safetensors = True, local_files_only = True)
        if has_refer:
            self.pipeline.load_ip_adapter(str(IP_ADAPTER_DIR),subfolder="", weight_name="ip-adapter_sd15.safetensors", image_encoder_folder="image_encoder", local_files_only=True)
        self.pipeline.enable_model_cpu_offload(device = device)
        self.has_control = has_control
        self.has_refer = has_refer
        return self.pipeline

    def check_model(self):
        if self.pipeline is None or self.pipeline.unet is None:
            raise RuntimeError("模型加载错误")
        unet = self.pipeline.unet
        assert unet.config.in_channels == 9 and unet.config.out_channels == 4

    def generate(self, image, mask, prompt, negative_prompt=None, control_image = None, guidance_scale=8.0, strength=0.8, num_inference_steps=20, controlnet_conditioning_scale=None,refer_image = None, ip_adapter_scale = 0.0, generator = None, callback_on_step_end=None):
        if not 0.0 <= ip_adapter_scale <=1.0:
            raise ValueError('scale应该在0-1之间')
        kwargs = {
            'image': image,
            'mask_image': mask,
            'prompt': prompt,
            'negative_prompt': negative_prompt,
            'generator': generator,
            'guidance_scale': guidance_scale,
            'strength': strength,
            'num_inference_steps': num_inference_steps,
            'height': image.height,
            'width': image.width
        }
        if callback_on_step_end is not None:
            kwargs['callback_on_step_end'] = callback_on_step_end
        self.check_model()
        if self.has_control:
            if control_image is None or controlnet_conditioning_scale is None:
                raise ValueError('请检查是否上传相关图和对应的参考程度')
            else:
                kwargs['control_image'] = control_image
                kwargs['controlnet_conditioning_scale'] = controlnet_conditioning_scale
        if self.has_refer:
            if ip_adapter_scale > 0.0:
                if refer_image is None:
                    raise ValueError('请上传参考图')
                kwargs['ip_adapter_image'] = refer_image
            else:
                kwargs['ip_adapter_image'] = Image.new('RGB',image.size,(0,0,0))
            self.pipeline.set_ip_adapter_scale(ip_adapter_scale)
        elif ip_adapter_scale > 0.0 or refer_image is not None:
            raise ValueError('还没加载成功')
        result = self.pipeline(**kwargs).images[0]
        return result