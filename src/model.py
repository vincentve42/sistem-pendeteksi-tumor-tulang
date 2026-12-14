import torch
import torch.nn as nn
from torchvision import models

ARCHS = ("efficientnet_b0", "efficientnet_b2", "resnet50", "convnext_tiny", "swin_t", "mobilenet_v3_large")


def buildModel(arch, numClasses, pretrained=True, dropout=0.3):
    if arch == "efficientnet_b0":
        model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None)
        model.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(model.classifier[1].in_features, numClasses))
    elif arch == "efficientnet_b2":
        model = models.efficientnet_b2(weights=models.EfficientNet_B2_Weights.DEFAULT if pretrained else None)
        model.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(model.classifier[1].in_features, numClasses))
    elif arch == "resnet50":
        model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT if pretrained else None)
        model.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(model.fc.in_features, numClasses))
    elif arch == "convnext_tiny":
        model = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None)
        model.classifier[2] = nn.Sequential(nn.Dropout(dropout), nn.Linear(model.classifier[2].in_features, numClasses))
    elif arch == "swin_t":
        model = models.swin_t(weights=models.Swin_T_Weights.DEFAULT if pretrained else None)
        model.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(model.head.in_features, numClasses))
    elif arch == "mobilenet_v3_large":
        model = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, numClasses)
    else:
        raise ValueError(f"Arsitektur '{arch}' tidak dikenal. Pilih dari {ARCHS}")
    return model


def headParameters(model, arch):
    if arch == "resnet50":
        head = model.fc
    elif arch == "swin_t":
        head = model.head
    else:
        head = model.classifier
    return list(head.parameters())


def setBackboneTrainable(model, arch, isTrainable):
    headIds = {id(p) for p in headParameters(model, arch)}
    for p in model.parameters():
        if id(p) not in headIds:
            p.requires_grad = isTrainable


def gradcamTargetLayer(model, arch):
    if arch == "resnet50":
        return model.layer4[-1]
    return model.features[-1]


def loadCheckpoint(ckptPath, device):
    ckpt = torch.load(ckptPath, map_location=device, weights_only=False)
    model = buildModel(ckpt["arch"], len(ckpt["classes"]), pretrained=False)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    return model, ckpt
