"""
AgroADAS Transforms

Applies identical spatial transformations to:
    - RGB image
    - semantic mask
    - normalized [0, 1] waypoints (when present)
"""

import random

import cv2
import numpy as np
import torch

try:
    from . import config
except ImportError:
    import config


class Compose:
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, sample):
        for t in self.transforms:
            sample = t(sample)
        return sample


class Resize:
    def __init__(self, width, height):
        self.width = width
        self.height = height

    def __call__(self, sample):
        sample["image"] = cv2.resize(
            sample["image"],
            (self.width, self.height),
            interpolation=cv2.INTER_LINEAR,
        )
        sample["mask"] = cv2.resize(
            sample["mask"],
            (self.width, self.height),
            interpolation=cv2.INTER_NEAREST,
        )
        # Normalized [0, 1] waypoints are invariant under Resize.
        return sample


class RandomHorizontalFlip:
    def __init__(self, probability=0.5):
        self.p = probability

    def __call__(self, sample):
        if random.random() >= self.p:
            return sample

        sample["image"] = cv2.flip(sample["image"], 1)
        sample["mask"] = cv2.flip(sample["mask"], 1)

        if "waypoints" in sample and sample["waypoints"] is not None:
            wp = np.asarray(sample["waypoints"], dtype=np.float32).copy()
            wp[:, 0] = 1.0 - wp[:, 0]
            sample["waypoints"] = wp

        return sample


class RandomBrightness:
    def __init__(self, delta=25):
        self.delta = delta

    def __call__(self, sample):
        image = sample["image"].astype(np.float32)
        value = random.uniform(-self.delta, self.delta)
        image = np.clip(image + value, 0, 255)
        sample["image"] = image.astype(np.uint8)
        return sample


class RandomContrast:
    def __init__(self, lower=0.8, upper=1.2):
        self.lower = lower
        self.upper = upper

    def __call__(self, sample):
        image = sample["image"].astype(np.float32)
        alpha = random.uniform(self.lower, self.upper)
        image = np.clip(image * alpha, 0, 255)
        sample["image"] = image.astype(np.uint8)
        return sample


class Normalize:
    def __init__(self, mean, std):
        self.mean = np.array(mean, dtype=np.float32)
        self.std = np.array(std, dtype=np.float32)

    def __call__(self, sample):
        image = sample["image"].astype(np.float32) / 255.0
        sample["image"] = (image - self.mean) / self.std
        return sample


class ToTensor:
    def __call__(self, sample):
        image = np.ascontiguousarray(sample["image"].transpose(2, 0, 1))
        sample["image"] = torch.tensor(image, dtype=torch.float32)
        sample["mask"] = torch.tensor(np.ascontiguousarray(sample["mask"]), dtype=torch.long)
        if "waypoints" in sample and sample["waypoints"] is not None:
            sample["waypoints"] = torch.tensor(
                np.ascontiguousarray(sample["waypoints"]), dtype=torch.float32
            )
        return sample


def build_train_transforms(width=config.IMAGE_WIDTH, height=config.IMAGE_HEIGHT):
    return Compose(
        [
            Resize(width, height),
            RandomHorizontalFlip(probability=0.5),
            RandomBrightness(delta=25),
            RandomContrast(lower=0.8, upper=1.2),
            Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensor(),
        ]
    )


def build_val_transforms(width=config.IMAGE_WIDTH, height=config.IMAGE_HEIGHT):
    return Compose(
        [
            Resize(width, height),
            Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensor(),
        ]
    )


train_transforms = build_train_transforms()
val_transforms = build_val_transforms()