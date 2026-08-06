"""
AgroADAS Transforms

Author: Mircea Suceveanu

Applies identical spatial transformations to:

    - RGB image
    - semantic mask

Waypoints are computed after transforms via Phi(B) in dataset.py and
are therefore not handled here.
"""

import random

import cv2
import numpy as np
import torch


class Compose:

    def __init__(self, transforms):

        self.transforms = transforms

    def __call__(self, sample):

        for t in self.transforms:

            sample = t(sample)

        return sample


############################################################


class Resize:

    def __init__(self, width, height):

        self.width = width
        self.height = height

    def __call__(self, sample):

        image = sample["image"]
        mask  = sample["mask"]

        image = cv2.resize(
            image,
            (self.width, self.height),
            interpolation=cv2.INTER_LINEAR
        )

        mask = cv2.resize(
            mask,
            (self.width, self.height),
            interpolation=cv2.INTER_NEAREST
        )

        sample["image"] = image
        sample["mask"]  = mask

        return sample


############################################################


class RandomHorizontalFlip:

    def __init__(self, probability=0.5):

        self.p = probability

    def __call__(self, sample):

        if random.random() > self.p:

            return sample

        image = sample["image"]
        mask  = sample["mask"]

        image = cv2.flip(image, 1)
        mask  = cv2.flip(mask,  1)

        sample["image"] = image
        sample["mask"]  = mask

        return sample


############################################################


class RandomBrightness:

    def __init__(self, delta=25):

        self.delta = delta

    def __call__(self, sample):

        image = sample["image"].astype(np.float32)

        value = random.uniform(-self.delta, self.delta)

        image += value

        image = np.clip(image, 0, 255)

        sample["image"] = image.astype(np.uint8)

        return sample


############################################################


class RandomContrast:

    def __init__(self, lower=0.8, upper=1.2):

        self.lower = lower
        self.upper = upper

    def __call__(self, sample):

        image = sample["image"].astype(np.float32)

        alpha = random.uniform(
            self.lower,
            self.upper
        )

        image *= alpha

        image = np.clip(image, 0, 255)

        sample["image"] = image.astype(np.uint8)

        return sample


############################################################


class Normalize:

    def __init__(self,
                 mean,
                 std):

        self.mean = np.array(mean)
        self.std = np.array(std)

    def __call__(self, sample):

        image = sample["image"].astype(np.float32)

        image /= 255.0

        image = (image - self.mean) / self.std

        sample["image"] = image

        return sample


############################################################


class ToTensor:

    def __call__(self, sample):

        image = sample["image"]

        image = image.transpose(2, 0, 1)

        sample["image"] = torch.tensor(image,            dtype=torch.float32)
        sample["mask"]  = torch.tensor(sample["mask"],  dtype=torch.long)

        return sample


############################################################
# Composed transform pipelines
############################################################

import config

train_transforms = Compose([
    Resize(config.IMAGE_WIDTH, config.IMAGE_HEIGHT),
    RandomHorizontalFlip(probability=0.5),
    RandomBrightness(delta=25),
    RandomContrast(lower=0.8, upper=1.2),
    Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ToTensor(),
])

val_transforms = Compose([
    Resize(config.IMAGE_WIDTH, config.IMAGE_HEIGHT),
    Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ToTensor(),
])