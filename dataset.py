"""
AgroADAS Dataset Loader

Author: Mircea Suceveanu

Loads:
    - RGB images
    - Semantic masks

Waypoints are derived automatically from the semantic boundary via the
Boundary-to-Waypoint Mapping Operator Phi (phi.py):

    W_gt = Phi(B),   B = partial L

Pipeline: I -> S -> L -> B -> Phi(B) -> W_gt

Folder structure:

datasets/
    train/
        images/
        masks/

"""

from pathlib import Path

import cv2
import numpy as np

import torch
from torch.utils.data import Dataset

from phi import phi
import config


class AgroADASDataset(Dataset):

    def __init__(
        self,
        root_dir,
        transforms=None
    ):

        self.root_dir = Path(root_dir)

        self.image_dir = self.root_dir / "images"
        self.mask_dir  = self.root_dir / "masks"

        self.transforms = transforms

        self.images = sorted(
            self.image_dir.glob("*")
        )

        if len(self.images) == 0:
            raise RuntimeError(
                f"No images found inside {self.image_dir}"
            )

    def __len__(self):

        return len(self.images)

    def load_image(self, path):

        image = cv2.imread(str(path))

        if image is None:
            raise RuntimeError(f"Cannot read {path}")

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        return image

    def load_mask(self, image_name):

        mask_path = self.mask_dir / image_name

        mask = cv2.imread(
            str(mask_path),
            cv2.IMREAD_GRAYSCALE
        )

        if mask is None:
            raise RuntimeError(f"Cannot read {mask_path}")

        return mask

    def __getitem__(self, idx):

        image_path = self.images[idx]

        image = self.load_image(image_path)

        mask = self.load_mask(image_path.name)

        sample = {
            "image": image,
            "mask":  mask,
        }

        # Apply spatial and photometric transforms (image + mask only)
        if self.transforms is not None:
            sample = self.transforms(sample)

        # W_gt = Phi(B) — derive waypoints from the (transformed) mask
        mask_np = (
            sample["mask"].numpy()
            if isinstance(sample["mask"], torch.Tensor)
            else sample["mask"]
        )
        waypoints = phi(mask_np, config.NUM_WAYPOINTS)
        sample["waypoints"] = torch.tensor(waypoints, dtype=torch.float32)

        return sample