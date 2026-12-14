import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)


@torch.no_grad()
def predictLoader(model, loader, device, useTta=False):
    model.eval()
    allProbs = []
    allLabels = []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        logits = model(x)
        if useTta:
            logits = (logits + model(torch.flip(x, dims=[3]))) / 2
        allProbs.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
        allLabels.append(y.numpy())
    return np.concatenate(allProbs), np.concatenate(allLabels)


def bestThreshold(yTrueBin, probPos, minSensitivity=None):
    if len(np.unique(yTrueBin)) < 2:
        return 0.5
    fpr, tpr, thr = roc_curve(yTrueBin, probPos)
    thr = np.clip(thr, 0.0, 1.0)
    if minSensitivity is not None:
        validIdx = np.where(tpr >= minSensitivity)[0]
        if len(validIdx):
            return float(thr[validIdx[0]])
    return float(thr[np.argmax(tpr - fpr)])


def computeMetrics(probs, labels, posIdx, threshold=0.5):
    numClasses = probs.shape[1]
    result = {}
    if numClasses == 2:
        yBin = (labels == posIdx).astype(int)
        probPos = probs[:, posIdx]
        predBin = (probPos >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(yBin, predBin, labels=[0, 1]).ravel()
        result["accuracy"] = accuracy_score(yBin, predBin)
        result["sensitivity"] = tp / (tp + fn) if (tp + fn) else 0.0
        result["specificity"] = tn / (tn + fp) if (tn + fp) else 0.0
        result["precision"] = tp / (tp + fp) if (tp + fp) else 0.0
        result["f1"] = f1_score(yBin, predBin, zero_division=0)
        result["auc"] = roc_auc_score(yBin, probPos) if len(np.unique(yBin)) > 1 else float("nan")
        result["threshold"] = threshold
        result["confusion"] = {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
    else:
        pred = probs.argmax(1)
        cm = confusion_matrix(labels, pred, labels=list(range(numClasses)))
        recalls = cm.diagonal() / np.maximum(cm.sum(1), 1)
        result["accuracy"] = accuracy_score(labels, pred)
        result["balanced_acc"] = float(recalls.mean())
        result["f1_macro"] = f1_score(labels, pred, average="macro", zero_division=0)
        result["sens_pos"] = float(recalls[posIdx])
        yPos = (labels == posIdx).astype(int)
        result["auc_pos"] = roc_auc_score(yPos, probs[:, posIdx]) if len(np.unique(yPos)) > 1 else float("nan")
        try:
            result["auc"] = roc_auc_score(labels, probs, multi_class="ovr", average="macro")
        except ValueError:
            result["auc"] = float("nan")
        result["per_class_recall"] = recalls.tolist()
        result["confusion_matrix"] = cm.tolist()
    return result


def formatMetrics(metrics):
    keys = ["accuracy", "balanced_acc", "sensitivity", "specificity", "precision", "f1", "f1_macro",
            "sens_pos", "auc_pos", "auc"]
    return "  ".join(f"{k}={metrics[k]:.4f}" for k in keys if k in metrics)
