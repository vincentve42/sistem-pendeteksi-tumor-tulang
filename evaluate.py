import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import classification_report, roc_auc_score, roc_curve
from torch.utils.data import DataLoader

from src.data import ImageListDataset, getTransforms
from src.metrics import computeMetrics, formatMetrics, predictLoader
from src.model import loadCheckpoint

OUTPUT_DIR = "outputs"
SPLIT_NAME = "test"
USE_TTA = True
BATCH_SIZE = 16
WORKERS = 2


def savePlots(reportDir, split, classes, posIdx, labels, pred, probs, metrics, titlePrefix):
    cm = np.zeros((len(classes), len(classes)), dtype=int)
    for t, p_ in zip(labels, pred):
        cm[t, p_] += 1
    fig, ax = plt.subplots(figsize=(5, 4.3))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)), classes, rotation=30, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    rowPct = cm / np.maximum(cm.sum(1, keepdims=True), 1) * 100
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, f"{cm[i, j]}\n({rowPct[i, j]:.0f}%)", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=10)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"{titlePrefix}Confusion matrix ({split})")
    fig.tight_layout()
    fig.savefig(reportDir / f"confusion_matrix_{split}.png", dpi=150)
    plt.close(fig)

    if len(np.unique(labels)) <= 1:
        return
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    if len(classes) == 2:
        fpr, tpr, _ = roc_curve((labels == posIdx).astype(int), probs[:, posIdx])
        ax.plot(fpr, tpr, label=f"{classes[posIdx]} AUC = {metrics['auc']:.3f}")
    else:
        for k, cname in enumerate(classes):
            yk = (labels == k).astype(int)
            if len(np.unique(yk)) < 2:
                continue
            fpr, tpr, _ = roc_curve(yk, probs[:, k])
            ax.plot(fpr, tpr, label=f"{cname} vs rest (AUC={roc_auc_score(yk, probs[:, k]):.3f})")
    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.set_xlabel("False positive rate (1 - specificity)")
    ax.set_ylabel("Sensitivity")
    ax.set_title(f"{titlePrefix}ROC ({split})")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(reportDir / f"roc_{split}.png", dpi=150)
    plt.close(fig)


def runEvaluation(output=OUTPUT_DIR, split=SPLIT_NAME, useTta=USE_TTA, batchSize=BATCH_SIZE, workers=WORKERS):
    baseOut = Path(output)
    splitFile = baseOut / "split.json"
    if not splitFile.exists():
        print(f"Split file tidak ditemukan: {splitFile}")
        return

    ensCkpts = sorted((baseOut / "ensemble").glob("*/best_model.pt"))
    if ensCkpts:
        ckptPaths = ensCkpts
        reportDir = baseOut / "ensemble"
    else:
        ckptPaths = [baseOut / "best_model.pt"]
        reportDir = baseOut

    for cp in ckptPaths:
        if not cp.exists():
            print(f"Checkpoint tidak ditemukan: {cp}. Jalankan python train.py dulu.")
            return

    with open(splitFile, "r", encoding="utf-8") as f:
        samples = json.load(f)[split]
    if not samples:
        print(f"Split '{split}' kosong.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    isEnsemble = len(ckptPaths) > 1
    allProbs = []
    members = []
    labels = None
    classes = None
    posIdx = None
    savedThr = 0.5

    for cp in ckptPaths:
        model, ckpt = loadCheckpoint(str(cp), device)
        classes = ckpt["classes"]
        posIdx = ckpt["pos_idx"]
        savedThr = ckpt.get("threshold", 0.5)
        _, evalTf = getTransforms(ckpt["img_size"])
        dl = DataLoader(ImageListDataset(samples, evalTf), batchSize, num_workers=workers)
        probs, y = predictLoader(model, dl, device, useTta=useTta)
        labels = y
        allProbs.append(probs)

        mSingle = computeMetrics(probs, y, posIdx, savedThr)
        members.append({"arch": ckpt["arch"], "epoch": ckpt["epoch"], "metrics": mSingle})
        if isEnsemble:
            print(f"{ckpt['arch']:16s} (ep={ckpt['epoch']:2d}) -> {formatMetrics(mSingle)}")

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    probs = np.mean(allProbs, axis=0) if isEnsemble else allProbs[0]
    thr = 0.5 if isEnsemble else savedThr
    mDefault = computeMetrics(probs, labels, posIdx, 0.5)
    metrics = computeMetrics(probs, labels, posIdx, thr)

    if isEnsemble:
        print(f"ENSEMBLE ({len(ckptPaths)} models | {split}) n={len(labels)}")
    else:
        print(f"[{split}] n={len(labels)}  arch={members[0]['arch']}  best_epoch={members[0]['epoch']}")

    if len(classes) == 2:
        print(f"  @threshold=0.500 : {formatMetrics(mDefault)}")
        print(f"  @threshold={thr:.3f} : {formatMetrics(metrics)}")
        pred = np.where(probs[:, posIdx] >= thr, posIdx, 1 - posIdx)
    else:
        print(f"  {formatMetrics(metrics)}")
        pred = probs.argmax(1)

    report = classification_report(labels, pred, target_names=classes, digits=4, zero_division=0)
    print(report)

    reportDir.mkdir(parents=True, exist_ok=True)
    titlePrefix = f"Ensemble ({len(ckptPaths)} models) " if isEnsemble else ""
    savePlots(reportDir, split, classes, posIdx, labels, pred, probs, metrics, titlePrefix)

    payload = {
        "mode": "ensemble" if isEnsemble else "single",
        "threshold": thr,
        "metrics": metrics,
        "metrics_at_0.5": mDefault,
        "members": members,
        "report": report,
    }
    outJson = reportDir / f"metrics_{split}.json"
    with open(outJson, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=1, default=float)


def main():
    runEvaluation()


if __name__ == "__main__":
    main()
