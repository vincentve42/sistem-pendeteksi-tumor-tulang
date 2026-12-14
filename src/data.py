import json
import os
from pathlib import Path

from PIL import Image, ImageOps
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from torchvision import transforms

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def listClassDirs(root):
    return sorted(d.name for d in root.iterdir() if d.is_dir() and not d.name.startswith("."))


def scanFolder(root, classes):
    samples = []
    for idx, cls in enumerate(classes):
        classDir = root / cls
        if not classDir.is_dir():
            continue
        for dirpath, _, files in os.walk(classDir):
            for f in sorted(files):
                if Path(f).suffix.lower() in IMG_EXTS:
                    samples.append((str(Path(dirpath) / f), idx))
    return samples


def findPositiveIndex(classes, positiveClass=None):
    if positiveClass:
        if positiveClass not in classes:
            raise ValueError(f"Kelas positif '{positiveClass}' tidak ada di {classes}")
        return classes.index(positiveClass)

    negatives = ("non", "normal", "healthy", "benign")
    for i, c in enumerate(classes):
        lc = c.lower()
        if any(k in lc for k in ("cancer", "oscc", "malignant", "carcinoma")) and not any(k in lc for k in negatives):
            return i
    return len(classes) - 1


def buildSplits(dataDir, outputDir, valSize=0.15, testSize=0.15, seed=42):
    splitFile = Path(outputDir) / "split.json"
    if splitFile.exists():
        with open(splitFile, "r", encoding="utf-8") as f:
            splitInfo = json.load(f)
        return splitInfo

    root = Path(dataDir)
    if not root.is_dir():
        raise FileNotFoundError(f"Folder data tidak ditemukan: {root}")

    subdirs = {d.lower(): d for d in listClassDirs(root)}
    if "train" in subdirs:
        trainRoot = root / subdirs["train"]
        classes = listClassDirs(trainRoot)
        trainList = scanFolder(trainRoot, classes)
        valList = scanFolder(root / subdirs["val"], classes) if "val" in subdirs else (
            scanFolder(root / subdirs["valid"], classes) if "valid" in subdirs else []
        )
        testList = scanFolder(root / subdirs["test"], classes) if "test" in subdirs else []
        if not valList:
            labels = [y for _, y in trainList]
            trainList, valList = train_test_split(trainList, test_size=valSize, stratify=labels, random_state=seed)
        if not testList:
            labels = [y for _, y in trainList]
            trainList, testList = train_test_split(trainList, test_size=testSize, stratify=labels, random_state=seed)
    else:
        classes = listClassDirs(root)
        if len(classes) < 2:
            raise ValueError(f"Minimal butuh 2 folder kelas di {root}, ketemu: {classes}")
        allSamples = scanFolder(root, classes)
        labels = [y for _, y in allSamples]
        trainVal, testList = train_test_split(allSamples, test_size=testSize, stratify=labels, random_state=seed)
        labelsTv = [y for _, y in trainVal]
        trainList, valList = train_test_split(
            trainVal, test_size=valSize / (1 - testSize), stratify=labelsTv, random_state=seed
        )

    splitInfo = {
        "classes": classes,
        "train": [list(s) for s in trainList],
        "val": [list(s) for s in valList],
        "test": [list(s) for s in testList],
    }
    splitFile.parent.mkdir(parents=True, exist_ok=True)
    with open(splitFile, "w", encoding="utf-8") as f:
        json.dump(splitInfo, f, indent=1)
    return splitInfo


class ImageListDataset(Dataset):
    def __init__(self, samples, transform=None):
        self.samples = [(p, int(y)) for p, y in samples]
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        imgPath, label = self.samples[i]
        img = Image.open(imgPath.replace("\\", "/")).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label

    @property
    def targets(self):
        return [y for _, y in self.samples]


class XRayPreprocess:
    def __call__(self, img):
        return ImageOps.autocontrast(img, cutoff=0.5)


class Letterbox:
    def __init__(self, size, fill=0):
        self.size = size
        self.fill = fill

    def __call__(self, img):
        w, h = img.size
        scale = self.size / max(w, h)
        newW = max(1, round(w * scale))
        newH = max(1, round(h * scale))
        img = img.resize((newW, newH), Image.BICUBIC)
        canvas = Image.new(img.mode, (self.size, self.size), (self.fill,) * len(img.getbands()))
        canvas.paste(img, ((self.size - newW) // 2, (self.size - newH) // 2))
        return canvas


def getTransforms(imgSize=512):
    trainTf = transforms.Compose([
        XRayPreprocess(),
        Letterbox(imgSize),
        transforms.RandomHorizontalFlip(),
        transforms.RandomAffine(degrees=15, translate=(0.06, 0.06), scale=(0.88, 1.15)),
        transforms.ColorJitter(brightness=0.25, contrast=0.30),
        transforms.RandomApply([transforms.GaussianBlur(3, sigma=(0.1, 1.2))], p=0.15),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        transforms.RandomErasing(p=0.2, scale=(0.02, 0.08)),
    ])
    evalTf = transforms.Compose([
        XRayPreprocess(),
        Letterbox(imgSize),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return trainTf, evalTf
