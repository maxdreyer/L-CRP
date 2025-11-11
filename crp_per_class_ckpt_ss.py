#!/usr/bin/env python3
import os
import argparse
from pathlib import Path
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp
import cv2
# --- CRP / Zennit (pip install zennit==0.4.6 zennit-crp==0.6.0)
from crp.attribution import CondAttribution
from crp.concepts import ChannelConcept
from crp.helper import get_layer_names
from zennit.canonizers import SequentialMergeBatchNorm
from zennit.composites import EpsilonPlusFlat

'''
python crp_per_class_ckpt_ss.py \
  --image datasets/custom_test/test/Images/scene_0628.jpeg \
  --checkpoint models/checkpoints/data_processed_citypark_25m_H1_Experiments_citypark_synthetic_25m_pretrained_unet_unet_miou0.5013_epoch60_best.pth \
  --num_classes 7 \
  --target_class 3 \
  --encoder_name resnet34 \
  --encoder_weights imagenet \
  --resize 512 \
  --out_dir output/single_crp

python crp_per_class_ckpt_ss.py \
  --image /work/pnaray2s/datasets/final/citypark/data_processed_citypark_25m/test/Images/scene_2014.jpeg \
  --checkpoint models/checkpoints/data_processed_citypark_25m_H1_Experiments_citypark_synthetic_25m_pretrained_unet_unet_miou0.5013_epoch60_best.pth \
  --num_classes 7 \
  --target_class 2 \
  --encoder_name resnet34 \
  --encoder_weights imagenet \
  --resize 512 \
  --out_dir output/single_crp

'''

def _extract_state_dict(blob):
    """Extract a torch state_dict from common checkpoint formats."""
    if isinstance(blob, dict):
        for key in ("state_dict", "model_state_dict", "model", "net", "weights"):
            sd = blob.get(key)
            if isinstance(sd, dict):
                return sd
    # already a state_dict?
    if isinstance(blob, dict) and all(isinstance(v, torch.Tensor) for v in blob.values()):
        return blob
    raise RuntimeError(
        "Could not locate a model state_dict in checkpoint (looked for state_dict/model_state_dict/...)."
    )


def load_smp_unet(num_classes: int,
                  ckpt_path: str,
                  encoder_name: str = "resnet34",
                  encoder_weights: str | None = None,
                  in_channels: int = 3) -> nn.Module:
    """Build SMP Unet and load weights (dropping head if class-count mismatches)."""
    model = smp.Unet(
        encoder_name=encoder_name,
        encoder_weights=encoder_weights,  # "imagenet" or None
        in_channels=in_channels,
        classes=num_classes,
        activation=None,                  # logits
    )
    if ckpt_path:
        print(f"[load] checkpoint: {ckpt_path}")
        blob = torch.load(ckpt_path, map_location="cpu")
        sd = _extract_state_dict(blob)
        # strip DDP prefix if present
        sd = {k.replace("module.", ""): v for k, v in sd.items()}
        # drop head if classes mismatch
        try:
            ckpt_classes = sd["segmentation_head.0.weight"].shape[0]
            model_classes = model.segmentation_head[0].weight.shape[0]
            if ckpt_classes != model_classes:
                print(f"[warn] checkpoint classes={ckpt_classes} != model classes={model_classes}; dropping head weights.")
                for k in list(sd.keys()):
                    if k.startswith("segmentation_head."):
                        sd.pop(k)
        except KeyError:
            pass
        missing, unexpected = model.load_state_dict(sd, strict=False)
        if missing:
            print("[load] missing keys (first 10):", list(missing)[:10])
        if unexpected:
            print("[load] unexpected keys (first 10):", list(unexpected)[:10])
    model.eval()
    return model


def load_image(image_path: str,
               resize: str = None,
               mean=(0.485, 0.456, 0.406),
               std=(0.229, 0.224, 0.225)):
    """Return (PIL RGB, tensor [1,3,H,W]) normalized for common encoders."""
    img = Image.open(image_path).convert("RGB")
    if resize is not None:
        s = str(resize).lower()
        if "x" in s:
            h, w = s.split("x")
            img = img.resize((int(w), int(h)), Image.BILINEAR)
        elif s.isdigit():
            s = int(s)
            img = img.resize((s, s), Image.BILINEAR)

    x = np.array(img).astype("float32") / 255.0
    x = (x - np.array(mean)[None, None, :]) / np.array(std, dtype="float32")[None, None, :]
    x = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0)  # [1,3,H,W]
    return img, x

class SegClassMeanWrapper(nn.Module):
    """Return mean logit of class c over HxW (per-sample scalar)."""
    def __init__(self, seg_model: nn.Module, target_class: int):
        super().__init__()
        self.m = seg_model
        self.c = int(target_class)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.m(x)              # [B,C,H,W]
        s = y[:, self.c].mean(dim=(-1,-2), keepdim=True)
        print("per-class mean logits:", s.tolist())
        return s  # [B,1]
    
class SegMaskWrapper(torch.nn.Module):
    """Scalar = mean logit of class c inside a binary mask M."""
    def __init__(self, seg_model, target_class, mask_01: torch.Tensor):
        super().__init__()
        self.m, self.c = seg_model, int(target_class)
        self.register_buffer("M", mask_01.float()[None, None])  # [1,1,H,W]
    def forward(self, x):
        y = self.m(x)[:, self.c:self.c+1]        # [B,1,H,W]
        num = (y * self.M).sum(dim=(-1,-2))
        den = self.M.sum(dim=(-1,-2)).clamp_min(1.0)
        return (num / den).squeeze(1)[:, None]   # [B,1] to use y=[0]


def crp_per_class_heatmap(base_model: nn.Module,
                          wrapped_model: nn.Module,
                          x: torch.Tensor,
                          pick_layer: str = None) -> tuple[np.ndarray, str]:
    """
    base_model: original Unet (for layer selection)
    wrapped_model: returns scalar [B] (mean logit of class c here)
    x: input [1,3,H,W]
    Returns: (heatmap [H,W], layer_name)
    """

    conv_names = get_layer_names(wrapped_model, [torch.nn.Conv2d])
    assert conv_names, "No Conv2d layers found in wrapped_model."

    if pick_layer is None:
        # prefer the last decoder conv, not the head
        # fallback to last conv if none matched
        decoder_like = [n for n in conv_names if "decoder" in n]
        pick_layer = (decoder_like[-1] if decoder_like else conv_names[-1])
    else:
        # adapt base-model names to wrapped namespace if needed
        if pick_layer not in conv_names and f"m.{pick_layer}" in conv_names:
            pick_layer = f"m.{pick_layer}"
    print(f"[info] using layer: {pick_layer}")

    # 2) make x a leaf that requires grad
    x = x.float().detach().requires_grad_(True)

    # 3) probe the channel count C at pick_layer (forward hook)
    layer_mod = dict(wrapped_model.named_modules())[pick_layer]
    shape_holder = {}
    def _hook(_, __, out):
        # out should be [B,C,h,w]
        shape_holder["shape"] = out.shape
    h = layer_mod.register_forward_hook(_hook)
    _ = wrapped_model(x)         # build graph and capture shape
    h.remove()

    if "shape" not in shape_holder or len(shape_holder["shape"]) < 4:
        raise RuntimeError(f"Expected conv output at {pick_layer} to be [B,C,h,w], got {shape_holder.get('shape')}")

    _, C, _, _ = shape_holder["shape"]
    channel_ids = list(range(C))           # explicit indices instead of "all"

    # 4) CRP: normal backward from the scalar output (y=[0]); NO start_layer
    composite = EpsilonPlusFlat([SequentialMergeBatchNorm()])
    attrib = CondAttribution(wrapped_model)

    # wrapper should return [B,1] so y=[0] is valid
    _ = wrapped_model(x)                   # build graph (no torch.no_grad())
    conditions = [{pick_layer: channel_ids, "y": [0]}]

    attr = attrib(
        x,
        conditions,
        composite,
        record_layer=[pick_layer],         # record this layer’s relevance
        # no start_layer, no init_rel
    )

    # 5) get heatmap: sum channels -> upsample to input size
    rel = attr.relevances[pick_layer]      # [1, C, h, w]
    rel = rel.sum(1, keepdim=True)         # [1, 1, h, w]
    rel_up = F.interpolate(rel, size=x.shape[-2:], mode="bilinear", align_corners=False)
    heat = rel_up[0, 0].detach().cpu().numpy()   # [H, W]
    return heat, pick_layer


def save_heat_and_overlay(rgb_pil: Image.Image,
                          heat_2d: np.ndarray,
                          out_prefix: Path,
                          alpha: float = 0.45):
    """Save .npy, heatmap.png (jet), and overlay.png."""
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    # raw npy
    npy_path = out_prefix.with_suffix(".npy")
    np.save(npy_path, heat_2d)

    # colorize
    h = heat_2d
    h = (h - float(h.min())) / (float(h.max()) - float(h.min()) + 1e-8)
    u8 = (h * 255.0).astype(np.uint8)

    try:
        jet = cv2.applyColorMap(u8, cv2.COLORMAP_JET)[:, :, ::-1]  # BGR->RGB
        heat_png = out_prefix.with_name(out_prefix.name + "_heat.png")
        Image.fromarray(jet).save(heat_png)

        # overlay
        jet_img = Image.fromarray(jet).resize(rgb_pil.size, Image.BILINEAR)
        jet_np = np.array(jet_img).astype("float32")
        rgb_np = np.array(rgb_pil).astype("float32")
        blend = (rgb_np * (1 - alpha) + jet_np * alpha).astype("uint8")
        overlay_png = out_prefix.with_name(out_prefix.name + "_overlay.png")
        Image.fromarray(blend).save(overlay_png)
        print(f"[ok] wrote\n  {npy_path}\n  {heat_png}\n  {overlay_png}")
    except Exception as e:
        # fallback: grayscale heat
        gray_png = out_prefix.with_name(out_prefix.name + "_heat_gray.png")
        Image.fromarray(u8).save(gray_png)
        print(f"[ok] wrote\n  {npy_path}\n  {gray_png}\n[warn] overlay failed: {e}")

def main():
    ap = argparse.ArgumentParser(
        description="CRP per-class (image-level) explanation for SMP-Unet on a single image."
    )
    ap.add_argument("--image", required=True, help="Path to RGB image")
    ap.add_argument("--checkpoint", required=True, help="Path to SMP-Unet checkpoint (.pth)")
    ap.add_argument("--out_dir", default="output/single_crp", help="Output directory")
    ap.add_argument("--num_classes", type=int, required=True, help="Number of classes for the Unet head")
    ap.add_argument("--target_class", type=int, required=True, help="Class index (train_id) to explain")
    ap.add_argument("--encoder_name", default="resnet34", help='E.g., "resnet34", "vgg13", ...')
    ap.add_argument("--encoder_weights", default=None, help='Use "imagenet" or None')
    ap.add_argument("--resize", default=None, help='Optional resize, e.g., 512 or "512x512"')
    ap.add_argument("--layer", default=None, help="Optional explicit layer name to analyze (Conv2d).")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out_dir, exist_ok=True)

    # 1) model
    model = load_smp_unet(
        num_classes=args.num_classes,
        ckpt_path=args.checkpoint,
        encoder_name=args.encoder_name,
        encoder_weights=None if str(args.encoder_weights).lower() in ("", "none") else args.encoder_weights,
        in_channels=3,
    ).to(device).eval()


    # # 2) data
    rgb, x = load_image(args.image, resize=args.resize)
    x = x.to(device, non_blocking=True).float() 


    with torch.no_grad():
        logits = model(x)                     # [1,C,H,W]
    pred = logits.argmax(1)                   # [1,H,W]
    mask_np = (pred[0].cpu().numpy() == args.target_class)  # True where class c
    M = torch.from_numpy(mask_np).to(x.device)

    wrapped = SegMaskWrapper(model, args.target_class, M).eval()
    # # 3) wrap to scalar (mean logit of class c)
    # wrapped = SegClassMeanWrapper(model, target_class=args.target_class).to(device).eval()

    # 4) CRP
    heat, used_layer = crp_per_class_heatmap(model, wrapped, x, pick_layer=args.layer)
    print(f"[info] used layer: {used_layer}")

    # 5) save
    stem = Path(args.image).stem
    out_prefix = Path(args.out_dir) / f"{stem}_class{args.target_class}"
    save_heat_and_overlay(rgb, heat, out_prefix, alpha=0.45)


if __name__ == "__main__":
    main()
