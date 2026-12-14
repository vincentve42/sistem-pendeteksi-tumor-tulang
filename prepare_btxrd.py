import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

BTXRD_DIR = "data/BTXRD"
OUTPUT_DIR = "outputs"
VAL_SIZE = 0.15
TEST_SIZE = 0.15
CACHE_SIZE = 768
SEED = 42

CLASSES = ["normal", "benign", "malignant"]
SITE_COLS = ["hand", "ulna", "radius", "humerus", "foot", "tibia", "fibula", "femur", "hip bone",
             "ankle-joint", "knee-joint", "hip-joint", "wrist-joint", "elbow-joint", "shoulder-joint"]
SUBTYPE_COLS = ["osteochondroma", "multiple osteochondromas", "simple bone cyst", "giant cell tumor",
                "osteofibroma", "synovial osteochondroma", "other bt", "osteosarcoma", "other mt"]


def makeLabels(df):
    y = np.zeros(len(df), dtype=int)
    y[df["benign"].values == 1] = 1
    y[df["malignant"].values == 1] = 2
    return y


def makeGroups(df):
    keyCols = ["center", "age", "gender", "tumor", "benign", "malignant"] + SUBTYPE_COLS + SITE_COLS
    keys = df[keyCols].astype(str).agg("|".join, axis=1).values
    groups = np.zeros(len(df), dtype=int)
    groupId = 0
    for i in range(1, len(df)):
        if keys[i] != keys[i - 1]:
            groupId += 1
        groups[i] = groupId
    return groups


def groupSplit(idx, y, groups, frac, seed):
    nSplits = max(2, int(round(1 / frac)))
    sgkf = StratifiedGroupKFold(n_splits=nSplits, shuffle=True, random_state=seed)
    rest, hold = next(sgkf.split(idx, y[idx], groups[idx]))
    return idx[rest], idx[hold]


def resizeImage(job):
    src, dst, size = job
    if dst.exists():
        return
    img = Image.open(src)
    img = img.convert("L") if img.mode not in ("L", "RGB") else img
    img.thumbnail((size, size), Image.BICUBIC)
    img.save(dst, quality=95)


def main():
    root = Path(BTXRD_DIR)
    df = pd.read_excel(root / "dataset.xlsx").sort_values("image_id").reset_index(drop=True)
    imgDir = root / "images"

    exists = df["image_id"].apply(lambda f: (imgDir / f).exists())
    if (~exists).any():
        df = df[exists].reset_index(drop=True)

    y = makeLabels(df)
    groups = makeGroups(df)

    if CACHE_SIZE > 0:
        cacheDir = root.parent / f"{root.name}_{CACHE_SIZE}"
        cacheDir.mkdir(parents=True, exist_ok=True)
        jobs = [(imgDir / f, cacheDir / (Path(f).stem + ".jpg"), CACHE_SIZE) for f in df["image_id"]]
        with ThreadPoolExecutor(8) as ex:
            list(ex.map(resizeImage, jobs))
        paths = [str(j[1]) for j in jobs]
    else:
        paths = [str(imgDir / f) for f in df["image_id"]]

    idx = np.arange(len(df))
    trainVal, testIdx = groupSplit(idx, y, groups, TEST_SIZE, SEED)
    trainIdx, valIdx = groupSplit(trainVal, y, groups, VAL_SIZE / (1 - TEST_SIZE), SEED)
    assert not (set(groups[trainIdx]) & set(groups[testIdx])) and not (set(groups[valIdx]) & set(groups[testIdx]))

    def pack(ix):
        return [[paths[i], int(y[i])] for i in sorted(ix)]

    splitInfo = {
        "classes": CLASSES,
        "train": pack(trainIdx),
        "val": pack(valIdx),
        "test": pack(testIdx),
    }
    outDir = Path(OUTPUT_DIR)
    outDir.mkdir(parents=True, exist_ok=True)
    with open(outDir / "split.json", "w", encoding="utf-8") as f:
        json.dump(splitInfo, f, indent=1)

    for name, ix in (("train", trainIdx), ("val", valIdx), ("test", testIdx)):
        c = Counter(y[ix])
        print(f"{name:5s}: {len(ix):4d}  " + "  ".join(f"{CLASSES[k]}={c.get(k, 0)}" for k in range(3)))


if __name__ == "__main__":
    main()
