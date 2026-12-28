from diffusers import StableDiffusionPipeline
from .img2img import Img2ImgModel
from .SAM_model import SAMModel
import torch
from paths import SD15_MODEL_DIR

class Model_manager():
    def __init__(self,device):
        self.Text2ImgModel=None
        self.SamModel = None

        self.device = device
        self.Img2ImgModel = None
    def load_all_models(self):

        #生成分割图
        self.SamModel = SAMModel(device = self.device)
        self.SamModel.load_model()
        #文生图
        self.Text2ImgModel=StableDiffusionPipeline.from_pretrained(str(SD15_MODEL_DIR),dtype=torch.float16,use_safetensors=True,local_files_only=True)
        self.Text2ImgModel.to(self.device)
        #图生图
        self.Img2ImgModel = Img2ImgModel()
        self.Img2ImgModel.load_model(self.device)


