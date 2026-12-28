from diffusers import ControlNetModel,MultiControlNetModel
import torch
import os
from PIL import Image
import time
import random
from .inpainting_model import InpaintingModel
from utils.preprocess_utils import resize_image
from paths import CONTROLNET_DIRS

class Img2ImgModel:

    def __init__(self, model_path=None):
        self.path = model_path

    def load_model(self,device):
        self.device = device
        #图生图1、纯粹图生图 2、图+mask生图
        self.CONTROL_ORDER = ('Canny','OpenPose','Depth')
        self.ControlNet = {
            'Canny':ControlNetModel.from_pretrained(str(CONTROLNET_DIRS['Canny']),dtype=torch.float16,variant='fp16',use_safetensors=True,local_files_only=True),
            'OpenPose':ControlNetModel.from_pretrained(str(CONTROLNET_DIRS['OpenPose']),dtype=torch.float16,variant='fp16',use_safetensors=True,local_files_only=True),
            'Depth':ControlNetModel.from_pretrained(str(CONTROLNET_DIRS['Depth']),dtype=torch.float16,variant='fp16',use_safetensors=True,local_files_only=True)
        }
        self.MultiControlNet = MultiControlNetModel(controlnets = [self.ControlNet[name] for name in self.CONTROL_ORDER])
        self.InpaintModel = InpaintingModel()
        self.InpaintModel.load_model(self.device,False,True)
        
        self.InpaintModel_control = InpaintingModel()
        self.InpaintModel_control.load_model(self.device,True,True,controlnet_model = self.MultiControlNet)

        self.InpaintModel_control_adapter = self.InpaintModel_control

        self.InpaintModel_adapter = self.InpaintModel

    def select_model(self,has_control=False):
        return self.InpaintModel_control if has_control else self.InpaintModel

    def check_model(self,has_control=False):
        model = self.select_model(has_control)

        if model is None or model.pipeline is None:
            raise ValueError('模型加载失败')

        model.check_model()

        return model

    def generate(self, image, mask, prompt, negative_prompt=None, control_image = None, guidance_scale=8.0, strength=0.8, num_inference_steps=20, controlnet_conditioning_scale=None,refer_image = None, ip_adapter_scale = 0.0, callback_on_step_end=None):
        controlnet_dict = {} if controlnet_conditioning_scale is None else controlnet_conditioning_scale
        controlimg_dict = {} if control_image is None else control_image
        image = resize_image(image, max_size=512, multiple=8, resample=Image.Resampling.LANCZOS)
        mask = resize_image(mask.convert('L'), max_size=512, multiple=8, resample=Image.Resampling.NEAREST)
        selected_names = []
        controlnet_scales = []
        controlnet_images = []
        for name in self.CONTROL_ORDER:
            scale = float(controlnet_dict.get(name,0.0))
            if not 0.0 <= scale <= 1.0:
                raise ValueError('scale要在0-1之间')
            if scale > 0.0:
                control_img = controlimg_dict.get(name)
                if control_img is None:
                    raise ValueError('你没有上传图像但你选择了对应的修改程度')

                selected_names.append(name)
                control_img = resize_image(control_img,max_size=512, multiple=8, resample=Image.Resampling.LANCZOS)
                controlnet_images.append(control_img)

            else:
                controlnet_images.append(Image.new('RGB',image.size,(0,0,0)))

            controlnet_scales.append(scale)
        has_control =  bool(selected_names)
        has_refer = ip_adapter_scale > 0.0

        if has_refer and refer_image is None:
            raise ValueError('你选择了使用参考板块，但是你没上传图像')

        model = self.check_model(has_control)
        seed = random.randint(0,2**32-1)
        generator = torch.Generator(device = 'cpu').manual_seed(seed)
        result = model.generate(image=image,mask = mask, prompt = prompt,negative_prompt = negative_prompt,control_image = controlnet_images if has_control else None, guidance_scale = guidance_scale,strength=strength, num_inference_steps=num_inference_steps,controlnet_conditioning_scale=controlnet_scales if has_control else None,refer_image=refer_image if has_refer else None,ip_adapter_scale=ip_adapter_scale,generator = generator, callback_on_step_end=callback_on_step_end)
        return result