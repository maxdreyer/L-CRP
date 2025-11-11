from typing import Dict, Any

from datasets.coco import coco_train, coco_test
from datasets.coco2017 import coco2017_train, coco2017_test
from datasets.cityscapes import cityscapes_train, cityscapes_test
from datasets.voc2012 import voc2012_train, voc2012_test

from datasets.custom_dataset import CustomDataset, custom_classes
import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2

def _build_transform(train: bool):
    pad_kwargs = dict(min_height=512, min_width=512, border_mode=cv2.BORDER_CONSTANT)
    try:
        pad = A.PadIfNeeded(**pad_kwargs, value=0, mask_value=255)   # newer A
    except TypeError:
        pad = A.PadIfNeeded(**pad_kwargs)                             # older A

    ops = [
        A.LongestMaxSize(max_size=1024),
        pad,
        A.Normalize(mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225)),
        ToTensorV2(),
    ]
    return A.Compose(ops)

def custom_train(root, split='train', **kwargs):
    """root should contain train/val/test; pass real_root via kwargs if you use color mapping."""
    return CustomDataset(
        synthetic_root=root,
        real_root=kwargs.get('real_root', None),
        split=split,
        transform=_build_transform(train=True),
        use_ignore_index=True,
        seed=kwargs.get('seed', 42),
    )


def custom_test(root, split='val', **kwargs):
    """Use split='test' for image-only runs."""
    return CustomDataset(
        synthetic_root=root,
        real_root=kwargs.get('real_root', None),
        split=split,
        transform=_build_transform(train=False),
        use_ignore_index=True,
        seed=kwargs.get('seed', 42),
    )


# number of active classes (ignore_in_eval == False)
N_CUSTOM = len([c for c in custom_classes if not c.ignore_in_eval])


DATASETS = {
    "coco2017":
        {"train": coco2017_train,
         "test": coco2017_test,
         "n_classes": 80},
    "coco":
        {"train": coco_train,
         "test": coco_test,
         "n_classes": 81},
    "cityscapes": 
        {"train": cityscapes_train,
         "test": cityscapes_test,
         "n_classes": 20},
    "voc2012":
        {"train": voc2012_train,
         "test": voc2012_test,
         "n_classes": 21},

    "custom":
        {"train": custom_train,
         "test": custom_test,
         "n_classes": N_CUSTOM},
}


def get_dataset(dataset_name: str) -> Dict[str, Any]:
    print("Initialize dataset:", dataset_name)
    if dataset_name in DATASETS:
        return DATASETS[dataset_name]
    else:
        raise ValueError(f"DATASET '{dataset_name}' not defined.")
