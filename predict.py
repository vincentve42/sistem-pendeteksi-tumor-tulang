import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from src.data import IMG_EXTS, Letterbox, getTransforms
from src.model import gradcamTargetLayer, loadCheckpoint

IMAGE_PATH = "grad"
SAVE_DIR = "outputs/predictions"
USE_GRADCAM = True


class GradCAM:
    def __init__(self, model, layer):
        self.model = model
        self.acts = None
        self.grads = None
        layer.register_forward_hook(self.onForward)

    def onForward(self, module, inp, out):
        self.acts = out
        if out.requires_grad:
            out.register_hook(lambda g: setattr(self, "grads", g))

    def __call__(self, x, classIdx):
        self.model.zero_grad(set_to_none=True)
        logits = self.model(x)
        logits[0, classIdx].backward()
        w = self.grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * self.acts).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam - cam.min()
        out = (cam / (cam.max() + 1e-8)).detach().cpu().numpy()
        self.acts = None
        self.grads = None
        return out


def overlayGradcam(img, cam, size):
    import matplotlib.cm as cm
    base = Letterbox(size)(img)
    heat = (cm.jet(cam)[..., :3] * 255).astype(np.uint8)
    return Image.blend(base, Image.fromarray(heat), alpha=0.4)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ensCkpts = sorted(Path("outputs/ensemble").glob("*/best_model.pt"))
    ckptPaths = ensCkpts if ensCkpts else [Path("outputs/best_model.pt")]

    loaded = [loadCheckpoint(str(cp), device) for cp in ckptPaths]
    classes = loaded[0][1]["classes"]
    posIdx = loaded[0][1]["pos_idx"]
    imgSize = loaded[0][1]["img_size"]
    thr = loaded[0][1].get("threshold", 0.5)
    _, evalTf = getTransforms(imgSize)

    srcPath = Path(IMAGE_PATH)
    paths = sorted(q for q in srcPath.rglob("*") if q.suffix.lower() in IMG_EXTS) if srcPath.is_dir() else [srcPath]
    if not paths:
        print(f"Tidak ada gambar ditemukan di {srcPath}")
        return

    saveDir = Path(SAVE_DIR)
    if USE_GRADCAM or len(paths) > 1:
        saveDir.mkdir(parents=True, exist_ok=True)

    camEngine = None
    if USE_GRADCAM:
        camModel, camCkpt = loaded[0]
        for model, ckpt in loaded:
            if ckpt["arch"] != "swin_t":
                camModel = model
                camCkpt = ckpt
                break
        camEngine = GradCAM(camModel, gradcamTargetLayer(camModel, camCkpt["arch"]))

    rows = []
    for path in paths:
        img = Image.open(path).convert("RGB")
        x = evalTf(img).unsqueeze(0).to(device)
        xFlip = torch.flip(x, dims=[3])
        with torch.no_grad():
            probList = []
            for model, _ in loaded:
                logits = (model(x) + model(xFlip)) / 2
                probList.append(torch.softmax(logits.float(), 1)[0].cpu().numpy())
            probs = np.mean(probList, axis=0)

        if len(classes) == 2:
            predIdx = posIdx if probs[posIdx] >= thr else 1 - posIdx
        else:
            predIdx = int(probs.argmax())
        label = classes[predIdx]
        probTxt = "  ".join(f"{c}={p_:.3f}" for c, p_ in zip(classes, probs))
        print(f"{path.name}: {label.upper()}  ({probTxt})")
        rows.append([str(path), label] + [f"{p_:.4f}" for p_ in probs])

        if camEngine:
            cam = camEngine(x.clone().requires_grad_(True), predIdx)
            overlayGradcam(img, cam, imgSize).save(saveDir / f"{path.stem}_gradcam_{label}.jpg")

    if len(paths) > 1:
        csvPath = saveDir / "predictions.csv"
        with open(csvPath, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["path", "prediction"] + [f"prob_{c}" for c in classes])
            w.writerows(rows)


if __name__ == "__main__":
    main()
