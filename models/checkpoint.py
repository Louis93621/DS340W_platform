"""Load this repository's full-module YOLO checkpoints on PyTorch 2.6+."""

from pathlib import PurePosixPath, PureWindowsPath

import torch
from torch import nn


def load_checkpoint(path):
    # Older YOLO checkpoints include the model and preprocessing objects.
    # Use a scoped, explicit list instead of enabling arbitrary pickle loading.
    from torchvision.transforms import Compose, Normalize

    from models import common as layers
    from models.yolo import ClassificationModel, DDetect, DetectionModel
    from utils.augmentations import CenterCrop, ToTensor

    allowed = [
        DetectionModel,
        ClassificationModel,
        DDetect,
        layers.AConv,
        layers.ELAN1,
        layers.SP,
        layers.ADown,
        layers.Concat,
        layers.Conv,
        layers.RepConvN,
        layers.SPPELAN,
        layers.RepNCSP,
        layers.RepNCSPELAN4,
        layers.DFL,
        layers.RepNBottleneck,
        layers.C3,
        layers.Classify,
        layers.Bottleneck,
        nn.MaxPool2d,
        nn.Upsample,
        nn.Conv2d,
        nn.Sequential,
        nn.Identity,
        nn.SiLU,
        nn.ModuleList,
        nn.BatchNorm2d,
        nn.Dropout,
        nn.Linear,
        nn.AdaptiveAvgPool2d,
        CenterCrop,
        ToTensor,
        Compose,
        Normalize,
        (PurePosixPath, "pathlib.PosixPath"),
        (PureWindowsPath, "pathlib.WindowsPath"),
    ]
    with torch.serialization.safe_globals(allowed):
        return torch.load(path, map_location="cpu", weights_only=True)
