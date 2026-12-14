import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import numpy as np
import torch
from PIL import Image, ImageTk

if getattr(sys, "frozen", False):
    ROOT_DIR = Path(sys.executable).resolve().parent
else:
    ROOT_DIR = Path(__file__).resolve().parent.parent
    if str(ROOT_DIR) not in sys.path:
        sys.path.insert(0, str(ROOT_DIR))

from predict import GradCAM, overlayGradcam
from src.data import Letterbox, getTransforms
from src.model import gradcamTargetLayer, loadCheckpoint

PREVIEW_SIZE = 360
CLASS_COLORS = {
    "normal": "#15803d",
    "benign": "#b45309",
    "malignant": "#b91c1c",
}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
loadedModels = []
classes = []
imgSize = 512
evalTf = None
camEngine = None
isBusy = False
selectedPath = None
origPhoto = None
heatPhoto = None
lastHeatmap = None
lastImageName = "heatmap.jpg"

root = None
pathVar = None
statusVar = None
browseBtn = None
predictBtn = None
saveBtn = None
origCanvas = None
heatCanvas = None
predLabel = None
probLabel = None


def buildUi():
    global pathVar, statusVar, browseBtn, predictBtn, saveBtn
    global origCanvas, heatCanvas, predLabel, probLabel

    root.title("Bone Cancer Detection")
    root.minsize(820, 620)

    style = ttk.Style()
    if "vista" in style.theme_names():
        style.theme_use("vista")
    elif "winnative" in style.theme_names():
        style.theme_use("winnative")

    mainFrame = ttk.Frame(root, padding=10)
    mainFrame.pack(fill="both", expand=True)

    inputGroup = ttk.LabelFrame(mainFrame, text="Input Gambar X-Ray", padding=8)
    inputGroup.pack(fill="x", pady=(0, 8))

    ttk.Label(inputGroup, text="File:").pack(side="left", padx=(0, 6))
    pathVar = tk.StringVar(value="")
    pathEntry = ttk.Entry(inputGroup, textvariable=pathVar, state="readonly")
    pathEntry.pack(side="left", fill="x", expand=True, padx=(0, 6))

    browseBtn = ttk.Button(inputGroup, text="Browse...", command=onBrowse, state="disabled")
    browseBtn.pack(side="left", padx=(0, 6))

    predictBtn = ttk.Button(inputGroup, text="Prediksi", command=onPredict, state="disabled")
    predictBtn.pack(side="left", padx=(0, 6))

    saveBtn = ttk.Button(inputGroup, text="Simpan Heatmap", command=onSaveHeatmap, state="disabled")
    saveBtn.pack(side="left")

    imgFrame = ttk.Frame(mainFrame)
    imgFrame.pack(fill="both", expand=True, pady=(0, 8))
    imgFrame.columnconfigure(0, weight=1)
    imgFrame.columnconfigure(1, weight=1)
    imgFrame.rowconfigure(0, weight=1)

    leftGroup = ttk.LabelFrame(imgFrame, text="Gambar Asli", padding=6)
    leftGroup.grid(row=0, column=0, sticky="nsew", padx=(0, 5))
    leftBox = tk.Frame(leftGroup, width=PREVIEW_SIZE, height=PREVIEW_SIZE, bg="white", relief="sunken", bd=1)
    leftBox.pack(fill="both", expand=True)
    leftBox.pack_propagate(False)
    origCanvas = tk.Label(leftBox, text="Belum ada gambar", bg="white", fg="#555555")
    origCanvas.pack(fill="both", expand=True)

    rightGroup = ttk.LabelFrame(imgFrame, text="Heatmap Grad-CAM", padding=6)
    rightGroup.grid(row=0, column=1, sticky="nsew", padx=(5, 0))
    rightBox = tk.Frame(rightGroup, width=PREVIEW_SIZE, height=PREVIEW_SIZE, bg="white", relief="sunken", bd=1)
    rightBox.pack(fill="both", expand=True)
    rightBox.pack_propagate(False)
    heatCanvas = tk.Label(rightBox, text="Heatmap belum tersedia", bg="white", fg="#555555")
    heatCanvas.pack(fill="both", expand=True)

    resGroup = ttk.LabelFrame(mainFrame, text="Hasil Prediksi", padding=8)
    resGroup.pack(fill="x")

    topRow = ttk.Frame(resGroup)
    topRow.pack(fill="x")
    ttk.Label(topRow, text="Prediksi:").pack(side="left")
    predLabel = tk.Label(topRow, text="-", font=("Segoe UI", 12, "bold"))
    predLabel.pack(side="left", padx=(8, 0))

    probLabel = ttk.Label(resGroup, text="", font=("Segoe UI", 9))
    probLabel.pack(anchor="w", pady=(4, 0))

    statusVar = tk.StringVar(value="Memuat model...")
    statusBar = tk.Label(
        root, textvariable=statusVar, relief="sunken", bd=1,
        anchor="w", padx=8, pady=3, font=("Segoe UI", 9)
    )
    statusBar.pack(side="bottom", fill="x")


def loadModelsWorker():
    global loadedModels, classes, imgSize, evalTf, camEngine

    try:
        ensDir = ROOT_DIR / "outputs" / "ensemble"
        ckptPaths = sorted(ensDir.glob("*/best_model.pt"))
        if not ckptPaths:
            singleCkpt = ROOT_DIR / "outputs" / "best_model.pt"
            if singleCkpt.exists():
                ckptPaths = [singleCkpt]
        if not ckptPaths:
            raise FileNotFoundError("Model tidak ditemukan di outputs/ensemble/ atau outputs/best_model.pt")

        loaded = []
        for cp in ckptPaths:
            loaded.append(loadCheckpoint(str(cp), device))

        firstCkpt = loaded[0][1]
        classes = firstCkpt["classes"]
        imgSize = firstCkpt["img_size"]
        _, evalTf = getTransforms(imgSize)

        camModel, camCkpt = loaded[0]
        for model, ckpt in loaded:
            if ckpt["arch"] != "swin_t":
                camModel = model
                camCkpt = ckpt
                break

        loadedModels = loaded
        camEngine = GradCAM(camModel, gradcamTargetLayer(camModel, camCkpt["arch"]))
        root.after(0, onModelsLoaded)
    except Exception as e:
        errMsg = str(e)
        root.after(0, lambda: onModelError(errMsg))


def onModelsLoaded():
    browseBtn.config(state="normal")
    devName = "GPU" if device.type == "cuda" else "CPU"
    statusVar.set(f"Siap ({len(loadedModels)} model | {devName})")


def onModelError(errMsg):
    statusVar.set("Gagal memuat model")
    messagebox.showerror("Error", errMsg)


def onBrowse():
    global selectedPath, origPhoto, heatPhoto, lastHeatmap

    if isBusy:
        return
    filePath = filedialog.askopenfilename(
        title="Pilih Gambar X-Ray",
        filetypes=[("Gambar X-Ray", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff *.webp"), ("Semua File", "*.*")],
    )
    if not filePath:
        return

    selectedPath = Path(filePath)
    pathVar.set(str(selectedPath))

    img = Image.open(selectedPath).convert("RGB")
    origPreview = Letterbox(PREVIEW_SIZE)(img)
    origPhoto = ImageTk.PhotoImage(origPreview)
    origCanvas.config(image=origPhoto, text="")

    heatCanvas.config(image="", text="Klik 'Prediksi' untuk membuat heatmap")
    heatPhoto = None
    lastHeatmap = None
    predLabel.config(text="-", fg="black")
    probLabel.config(text="")

    predictBtn.config(state="normal")
    saveBtn.config(state="disabled")
    statusVar.set(f"Gambar dipilih: {selectedPath.name}")


def onPredict():
    global isBusy

    if isBusy or selectedPath is None:
        return
    isBusy = True
    browseBtn.config(state="disabled")
    predictBtn.config(state="disabled")
    saveBtn.config(state="disabled")
    statusVar.set("Memproses prediksi & heatmap...")
    threading.Thread(target=predictWorker, args=(selectedPath,), daemon=True).start()


def predictWorker(imgPath):
    try:
        img = Image.open(imgPath).convert("RGB")
        x = evalTf(img).unsqueeze(0).to(device)
        xFlip = torch.flip(x, dims=[3])
        with torch.no_grad():
            probList = []
            for model, _ in loadedModels:
                logits = (model(x) + model(xFlip)) / 2
                probList.append(torch.softmax(logits.float(), 1)[0].cpu().numpy())
            probs = np.mean(probList, axis=0)

        predIdx = int(probs.argmax())
        cam = camEngine(x.clone().requires_grad_(True), predIdx)
        heatImg = overlayGradcam(img, cam, imgSize)
        heatPreview = Letterbox(PREVIEW_SIZE)(heatImg)
        root.after(0, lambda: onPredictDone(imgPath, heatPreview, heatImg, predIdx, probs))
    except Exception as e:
        errMsg = str(e)
        root.after(0, lambda: onPredictError(errMsg))


def onPredictDone(imgPath, heatPreview, heatImg, predIdx, probs):
    global isBusy, heatPhoto, lastHeatmap, lastImageName

    heatPhoto = ImageTk.PhotoImage(heatPreview)
    lastHeatmap = heatImg
    lastImageName = f"{imgPath.stem}_heatmap_{classes[predIdx]}.jpg"
    heatCanvas.config(image=heatPhoto, text="")

    predName = classes[predIdx]
    predColor = CLASS_COLORS.get(predName.lower(), "black")
    predLabel.config(text=f"{predName.upper()} ({probs[predIdx] * 100:.1f}%)", fg=predColor)

    parts = []
    for cls, p in zip(classes, probs):
        parts.append(f"{cls.capitalize()}: {p * 100:.1f}%")
    probLabel.config(text="   |   ".join(parts))

    isBusy = False
    browseBtn.config(state="normal")
    predictBtn.config(state="normal")
    saveBtn.config(state="normal")
    statusVar.set(f"Selesai: {imgPath.name}")


def onPredictError(errMsg):
    global isBusy

    isBusy = False
    browseBtn.config(state="normal")
    predictBtn.config(state="normal")
    statusVar.set("Terjadi error")
    messagebox.showerror("Error Prediksi", errMsg)


def onSaveHeatmap():
    if lastHeatmap is None:
        return
    savePath = filedialog.asksaveasfilename(
        title="Simpan Heatmap",
        initialfile=lastImageName,
        defaultextension=".jpg",
        filetypes=[("JPEG", "*.jpg"), ("PNG", "*.png")],
    )
    if not savePath:
        return
    lastHeatmap.save(savePath)
    statusVar.set(f"Heatmap disimpan: {Path(savePath).name}")


def main():
    global root
    root = tk.Tk()
    buildUi()
    threading.Thread(target=loadModelsWorker, daemon=True).start()
    root.mainloop()


if __name__ == "__main__":
    main()
