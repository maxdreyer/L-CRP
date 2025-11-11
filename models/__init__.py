import torch

from models.deeplabv3plus import get_deeplabv3plus
from models.smp import get_smp
from models.yolov5 import get_yolov5
from models.yolov6 import get_yolov6
from models.ssd import get_ssd
from . import smp as smp_mod

MODELS = {
    # object detectors
    "yolov5": get_yolov5,
    "yolov6": get_yolov6,
    "ssd": get_ssd,
    # segmentation models
    "unet": get_smp("unet"),
    # "smp_unet_vgg13": lambda classes, ckpt=None, **kw: smp_mod.get_model(classes=classes, ckpt=ckpt, encoder_name="vgg13"),
    "deeplabv3plus": get_deeplabv3plus,
}

def get_model(model_name: str, **kwargs) -> torch.nn.Module:
    if model_name in MODELS:
        model = MODELS[model_name](**kwargs)
        return model
    else:
        print(f"Model {model_name} not available")
        exit()
