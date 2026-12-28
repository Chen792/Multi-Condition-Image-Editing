import torch
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
import numpy as np
import threading
from paths import SAM2_CHECKPOINT

class SAMModel():
    def __init__(self, checkpoint_path=None, model_cfg="configs/sam2.1/sam2.1_hiera_t.yaml", device="cuda"):
        self.SamModel = None
        self.checkpoint_path = str(checkpoint_path or SAM2_CHECKPOINT)
        self.model_cfg = model_cfg
        self.device = device
        self.predictors = {}
        self.image_sessions = set()
        self.lock = threading.RLock()
    def load_model(self):
        if self.SamModel is not None:
            return self.SamModel
        self.SamModel = build_sam2(self.model_cfg,self.checkpoint_path,self.device)
        return self.SamModel

    def check_model(self):
        if self.SamModel is None:
            raise RuntimeError('you have not loaded the SAMmodel')
        return True

    def get_predictor(self,session_id):
        self.check_model()
        if session_id not in self.predictors:
            self.predictors[session_id] = SAM2ImagePredictor(self.SamModel)
        return self.predictors[session_id]

    def set_image(self, image,session_id):
        self.check_model()
        with self.lock:
            predictor = self.get_predictor(session_id)
            image = np.asarray(image.convert("RGB")).copy()
            predictor.set_image(image)
            self.image_sessions.add(session_id)

    def predict(self, point_coords = None, point_labels = None, box = None, mask_input = None, multimask_output = True,session_id = None):
        with self.lock:
            self.check_model()
            if not self.has_image(session_id):
                raise RuntimeError('you have not set the image')
            predictor = self.predictors[session_id]
            masks, scores, logits = predictor.predict(point_coords, point_labels, box, mask_input, multimask_output)
            best_index = np.argmax(scores)
            best_mask = masks[best_index].astype(bool)
            best_logits = logits[best_index : best_index + 1]
        return best_mask, best_logits
    
    def has_image(self,session_id):
        with self.lock:
            return session_id in self.image_sessions

    def clear_session(self,session_id):
        with self.lock:
            self.predictors.pop(session_id,None)
            self.image_sessions.discard(session_id)
    
