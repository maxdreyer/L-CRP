import argparse, os, numpy as np
from pathlib import Path

try:
    import cv2
except Exception:
    cv2 = None
from PIL import Image

def to_uint8(h):
    h = (h - h.min()) / (h.max() - h.min() + 1e-8)
    return (h * 255).astype(np.uint8)

def load_heat(path):
    arr = np.load(path, allow_pickle=True)
    if isinstance(arr, np.ndarray) and arr.ndim == 2:
        return arr
    if isinstance(arr, np.ndarray) and arr.ndim == 3:
        # assume [C,H,W] -> sum channels
        return arr.sum(0)
    if isinstance(arr, np.ndarray) and arr.dtype == object:
        d = arr.item()
        for k in ["relevance", "map", "heat", "R"]:
            if k in d:
                h = d[k]
                return h.sum(0) if hasattr(h, "ndim") and h.ndim == 3 else h
        raise KeyError(f"Unknown keys in {path}: {list(d.keys())}")
    raise TypeError(f"Unsupported array shape/type for {path}: {type(arr)}, {getattr(arr,'shape',None)}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", required=True, help="Folder with .npy files")
    ap.add_argument("--out_dir", required=True, help="Where to write .png")
    ap.add_argument("--images_dir", default="", help="(optional) folder with original images to overlay")
    ap.add_argument("--alpha", type=float, default=0.4, help="overlay opacity")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    for npy_path in sorted(Path(args.in_dir).glob("*.npy")):
        heat = load_heat(npy_path)
        heat_u8 = to_uint8(heat)

        # colorize
        if cv2 is None:
            # fallback: save raw jet via PIL (no OpenCV)
            import matplotlib.pyplot as plt
            import matplotlib.cm as cm
            cmap = cm.get_cmap("jet")
            colored = (cmap(heat_u8 / 255.0)[:,:,:3] * 255).astype("uint8")
        else:
            colored = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)[:,:,::-1]  # BGR->RGB

        out_name = npy_path.with_suffix(".png").name

        if args.images_dir:
            # try to find an image with the same stem
            stem = npy_path.stem
            cand = None
            for ext in (".png",".jpg",".jpeg",".bmp"):
                p = Path(args.images_dir) / f"{stem}{ext}"
                if p.exists():
                    cand = p; break
            if cand:
                img = Image.open(cand).convert("RGB")
                img = img.resize((colored.shape[1], colored.shape[0]))
                img_np = np.array(img)
                blended = (img_np*(1-args.alpha) + colored*args.alpha).astype("uint8")
                Image.fromarray(blended).save(Path(args.out_dir)/out_name)
                continue  # done

        Image.fromarray(colored).save(Path(args.out_dir)/out_name)

if __name__ == "__main__":
    main()
