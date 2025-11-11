# import segmentation_models_pytorch as smp
# import torch
# import os 

# SMP_MODELS = {
#     "unet": smp.Unet,
# }

# CONFIGS = {
#     "unet": {
#         "in_channels": 3,
#         "encoder_name": "vgg13",
#         "encoder_weights": "imagenet",
#         "ckpt_path": "models/checkpoints/smp_unet_vgg13_cityscapes.pth"
#     }
# }

# # CONFIGS = {
# #     "unet": {
# #         "in_channels": 3,
# #         "encoder_name": "resnet34",
# #         "encoder_weights": "imagenet",
# #         "ckpt_path": "models/checkpoints/data_processed_citypark_25m_H1_Experiments_citypark_synthetic_25m_pretrained_unet_unet_miou0.5013_epoch60_best.pth"
# #     }
# # }

# def _resolve_state_dict(obj):
#     """Extract a torch state_dict from many common training checkpoint formats."""
#     if isinstance(obj, dict):
#         for key in ["state_dict", "model_state_dict", "model", "net", "weights"]:
#             sd = obj.get(key)
#             if isinstance(sd, dict):
#                 return sd
#     # maybe it is already a state_dict (mapping of tensors)
#     if isinstance(obj, dict) and all(isinstance(v, torch.Tensor) for v in obj.values()):
#         return obj
#     raise RuntimeError("Could not locate a model state_dict in the checkpoint.")

# def _strip_ddp_prefix(sd):
#     return {k.replace("module.", ""): v for k, v in sd.items()}

# def get_smp(model_name: str):
#     def get_model(**kwargs):
#         cfg = CONFIGS[model_name]

#         model_kwargs = {
#             "in_channels": kwargs.get("in_channels", cfg["in_channels"]),
#             "classes":     kwargs["classes"],  # required
#             "encoder_name": kwargs.get("encoder_name", cfg["encoder_name"]),
#             "encoder_weights": kwargs.get("encoder_weights", cfg["encoder_weights"]),
#         }
#         model = SMP_MODELS[model_name](**model_kwargs)

#         # prefer CLI/path provided via kwargs over config
#         ckpt_path = kwargs.get("ckpt_path") or kwargs.get("ckpt") or cfg.get("ckpt_path", "")
#         if ckpt_path:
#             if not os.path.isabs(ckpt_path):
#                 # resolve relative to repo root if you like; or leave as-is
#                 pass
#             print("Loaded checkpoint", ckpt_path)
#             blob = torch.load(ckpt_path, map_location="cpu")
#             sd = _resolve_state_dict(blob)
#             sd = _strip_ddp_prefix(sd)
#             missing, unexpected = model.load_state_dict(sd, strict=False)
#             if missing:
#                 print("  missing keys:", list(missing)[:5], "..." if len(missing) > 5 else "")
#             if unexpected:
#                 print("  unexpected keys:", list(unexpected)[:5], "..." if len(unexpected) > 5 else "")

#         model.eval()
#         return model

#     return get_model

import segmentation_models_pytorch as smp
import torch

SMP_MODELS = {
    "unet": smp.Unet,
}

CONFIGS = {
    "unet": {
        "in_channels": 3,
        "encoder_name": "vgg13",
        "encoder_weights": "imagenet",
        "ckpt_path": "models/checkpoints/smp_unet_vgg13_cityscapes.pth"
    }
}


def get_smp(model_name: str):
    def get_model(**kwargs):
        cfg = CONFIGS[model_name]
        model_kwargs = {
            k: kwargs[k] if k in kwargs.keys() else cfg[k]
            for k in ["in_channels", "classes", "encoder_name", "encoder_weights"]
        }
        model = SMP_MODELS[model_name](**model_kwargs)

        if "ckpt_path" in kwargs:
            print("Loaded checkpoint", kwargs["ckpt_path"])
            model.load_state_dict(torch.load(kwargs["ckpt_path"]))
        elif "ckpt_path" in cfg:
            print("Loaded checkpoint", cfg["ckpt_path"])
            model.load_state_dict(torch.load(cfg["ckpt_path"]))

        return model

    return get_model