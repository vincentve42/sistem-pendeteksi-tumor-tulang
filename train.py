import gc
import json
import math
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.data import ImageListDataset, buildSplits, findPositiveIndex, getTransforms
from src.metrics import bestThreshold, computeMetrics, formatMetrics, predictLoader
from src.model import (
    buildModel,
    headParameters,
    setBackboneTrainable,
)

DATA_DIR = "data"
OUTPUT_DIR = "outputs"
EPOCHS = 50
FREEZE_EPOCHS = 2
WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.05
MIXUP = 0.2
PATIENCE = 15
VAL_SIZE = 0.15
TEST_SIZE = 0.15
WORKERS = 2
SEED = 42

ENSEMBLE_MODELS = [
    {
        "arch": "convnext_tiny",
        "img_size": 512,
        "batch_size": 4,
        "grad_accum": 3,
        "lr": 5e-4,
        "backbone_lr_mult": 0.3,
        "seed": 42,
    },
    {
        "arch": "efficientnet_b2",
        "img_size": 512,
        "batch_size": 6,
        "grad_accum": 2,
        "lr": 8e-4,
        "backbone_lr_mult": 0.3,
        "seed": 43,
    },
    {
        "arch": "swin_t",
        "img_size": 512,
        "batch_size": 4,
        "grad_accum": 3,
        "lr": 3e-4,
        "backbone_lr_mult": 0.25,
        "seed": 44,
    },
]


def seedEverything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def trainSingle(outputDir, cfg):
    arch = cfg["arch"]
    imgSize = cfg["img_size"]
    batchSize = cfg["batch_size"]
    gradAccum = cfg["grad_accum"]
    lr = cfg["lr"]
    backboneLrMult = cfg["backbone_lr_mult"]
    seed = cfg["seed"]

    seedEverything(seed)
    outDir = Path(outputDir)
    outDir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpuName = f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""
    print(f"arch={arch}  img_size={imgSize}  device={device}{gpuName}")

    splitInfo = buildSplits(DATA_DIR, str(outDir), VAL_SIZE, TEST_SIZE, seed)
    classes = splitInfo["classes"]
    posIdx = findPositiveIndex(classes)

    trainTf, evalTf = getTransforms(imgSize)
    trainDs = ImageListDataset(splitInfo["train"], trainTf)
    valDs = ImageListDataset(splitInfo["val"], evalTf)
    usePin = device.type == "cuda"
    trainDl = DataLoader(trainDs, batchSize, shuffle=True, num_workers=WORKERS,
                         pin_memory=usePin, drop_last=len(trainDs) > batchSize,
                         persistent_workers=WORKERS > 0)
    valDl = DataLoader(valDs, batchSize, shuffle=False, num_workers=WORKERS,
                       pin_memory=usePin, persistent_workers=WORKERS > 0)

    counts = np.bincount(trainDs.targets, minlength=len(classes)).astype(np.float32)
    classWeights = counts.sum() / (len(classes) * np.maximum(counts, 1))
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(classWeights, device=device),
                                    label_smoothing=LABEL_SMOOTHING)

    model = buildModel(arch, len(classes), pretrained=True).to(device)
    headParams = headParameters(model, arch)
    headIds = {id(p) for p in headParams}
    backboneParams = [p for p in model.parameters() if id(p) not in headIds]
    optimizer = torch.optim.AdamW([
        {"params": headParams, "lr": lr},
        {"params": backboneParams, "lr": lr * backboneLrMult},
    ], weight_decay=WEIGHT_DECAY)

    accumSteps = max(1, gradAccum)
    stepsPerEpoch = max(1, math.ceil(len(trainDl) / accumSteps))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=[lr, lr * backboneLrMult],
        total_steps=EPOCHS * stepsPerEpoch, pct_start=0.15)
    useAmp = (device.type == "cuda") and (arch not in ("convnext_tiny", "swin_t"))
    scaler = torch.amp.GradScaler("cuda", enabled=useAmp)

    history = []
    bestKey = None
    bestEpoch = -1
    badCount = 0

    for epoch in range(1, EPOCHS + 1):
        isFrozen = epoch <= FREEZE_EPOCHS
        setBackboneTrainable(model, arch, not isFrozen)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        t0 = time.time()
        runLoss = 0.0
        totalSamples = 0
        numBatches = len(trainDl)

        for step, (x, y) in enumerate(trainDl, 1):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            useMixup = (not isFrozen) and MIXUP > 0 and random.random() < 0.4
            if useMixup:
                lam = float(np.random.beta(MIXUP, MIXUP))
                perm = torch.randperm(x.size(0), device=device)
                xIn = lam * x + (1.0 - lam) * x[perm]
                yB = y[perm]
            else:
                xIn = x

            with torch.autocast(device_type=device.type, enabled=useAmp):
                logits = model(xIn)
                if useMixup:
                    loss = lam * criterion(logits, y) + (1.0 - lam) * criterion(logits, yB)
                else:
                    loss = criterion(logits, y)

            scaler.scale(loss / accumSteps).backward()
            if step % accumSteps == 0 or step == numBatches:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaleBefore = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if (not useAmp) or (scaler.get_scale() >= scaleBefore):
                    scheduler.step()

            runLoss += loss.item() * x.size(0)
            totalSamples += x.size(0)

        trainLoss = runLoss / max(totalSamples, 1)
        probs, labels = predictLoader(model, valDl, device)
        valLoss = nn.functional.nll_loss(
            torch.log(torch.tensor(probs).clamp_min(1e-7)), torch.tensor(labels)).item()
        metrics = computeMetrics(probs, labels, posIdx, 0.5)
        history.append({"epoch": epoch, "train_loss": trainLoss, "val_loss": valLoss,
                        **{k: v for k, v in metrics.items() if isinstance(v, float)}})
        tag = "(frozen) " if isFrozen else ""
        print(f"[ep {epoch:3d}/{EPOCHS}] {tag}train_loss={trainLoss:.4f} val_loss={valLoss:.4f} "
              f"{formatMetrics(metrics)} ({time.time() - t0:.0f}s)")

        auc = metrics.get("auc", float("nan"))
        auc = 0.0 if np.isnan(auc) else auc
        score = auc if len(classes) == 2 else 0.5 * auc + 0.5 * metrics["balanced_acc"]
        key = (score, -valLoss)
        if bestKey is None or key > bestKey:
            bestKey = key
            bestEpoch = epoch
            badCount = 0
            thr = 0.5
            if len(classes) == 2:
                thr = bestThreshold((labels == posIdx).astype(int), probs[:, posIdx])
            torch.save({
                "model": model.state_dict(), "arch": arch, "classes": classes,
                "pos_idx": posIdx, "img_size": imgSize, "threshold": thr,
                "epoch": epoch, "val_metrics": metrics,
            }, outDir / "best_model.pt")
        elif not isFrozen:
            badCount += 1
            if badCount >= PATIENCE:
                print(f"Early stopping di epoch {epoch}")
                break

    with open(outDir / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=1)
    ckptPath = outDir / "best_model.pt"
    print(f"{arch} selesai (best epoch={bestEpoch})")

    del model, optimizer, scheduler, trainDl, valDl
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return ckptPath


def checkExistingModel(baseCkpt, arch, imgSize, dstCkpt):
    if dstCkpt.exists():
        print(f"{arch} sudah ada, skip.")
        return True
    if baseCkpt.exists():
        ckpt = torch.load(baseCkpt, map_location="cpu", weights_only=False)
        if ckpt.get("arch") == arch and ckpt.get("img_size") == imgSize:
            dstCkpt.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(baseCkpt, dstCkpt)
            print(f"{arch} sudah ada, skip.")
            return True
    return False


def main():
    baseOut = Path(OUTPUT_DIR)
    baseOut.mkdir(parents=True, exist_ok=True)
    buildSplits(DATA_DIR, str(baseOut), VAL_SIZE, TEST_SIZE, SEED)
    baseSplit = baseOut / "split.json"
    baseCkpt = baseOut / "best_model.pt"
    ensDir = baseOut / "ensemble"
    ensDir.mkdir(parents=True, exist_ok=True)

    for cfg in ENSEMBLE_MODELS:
        arch = cfg["arch"]
        memberDir = ensDir / arch
        memberDir.mkdir(parents=True, exist_ok=True)
        dstSplit = memberDir / "split.json"
        if not dstSplit.exists():
            shutil.copy2(baseSplit, dstSplit)

        dstCkpt = memberDir / "best_model.pt"
        if checkExistingModel(baseCkpt, arch, cfg["img_size"], dstCkpt):
            continue

        trainSingle(str(memberDir), cfg)

    from evaluate import runEvaluation
    runEvaluation(output=str(baseOut))


if __name__ == "__main__":
    main()
