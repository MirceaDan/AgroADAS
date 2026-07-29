"""
AgroADAS Transforms

Author: Mircea Suceveanu

Applies identical transformations to:

    - RGB image
    - semantic mask
    - waypoint coordinates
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
        mask = sample["mask"]
        waypoints = sample["waypoints"]

        h, w = image.shape[:2]

        sx = self.width / w
        sy = self.height / h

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

        waypoints[:, 0] *= sx
        waypoints[:, 1] *= sy

        sample["image"] = image
        sample["mask"] = mask
        sample["waypoints"] = waypoints

        return sample


############################################################


class RandomHorizontalFlip:

    def __init__(self, probability=0.5):

        self.p = probability

    def __call__(self, sample):

        if random.random() > self.p:

            return sample

        image = sample["image"]
        mask = sample["mask"]
        waypoints = sample["waypoints"]

        width = image.shape[1]

        image = cv2.flip(image, 1)
        mask = cv2.flip(mask, 1)

        waypoints[:, 0] = width - waypoints[:, 0]

        sample["image"] = image
        sample["mask"] = mask
        sample["waypoints"] = waypoints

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

        image = torch.tensor(
            image,
            dtype=torch.float32
        )

        mask = torch.tensor(
            sample["mask"],
            dtype=torch.long
        )

        waypoints = torch.tensor(
            sample["waypoints"],
            dtype=torch.float32
        )

        sample["image"] = image
        sample["mask"] = mask
        sample["waypoints"] = waypoints

        return sample