"""
AgroADAS Dataset Loader

Author: Mircea Suceveanu

Loads:
    - RGB images
    - Semantic masks
    - Waypoint annotations

Folder structure:

datasets/
    train/
        images/
        masks/
        waypoints/

"""

from pathlib import Path
import json

import cv2
import numpy as np

import torch
from torch.utils.data import Dataset


class AgroADASDataset(Dataset):

    def __init__(
        self,
        root_dir,
        transforms=None
    ):

        self.root_dir = Path(root_dir)

        self.image_dir = self.root_dir / "images"
        self.mask_dir = self.root_dir / "masks"
        self.waypoint_dir = self.root_dir / "waypoints"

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

    def load_waypoints(self, image_name):

        json_name = Path(image_name).stem + ".json"

        json_path = self.waypoint_dir / json_name

        if not json_path.exists():

            raise RuntimeError(
                f"Waypoint file missing: {json_path}"
            )

        with open(json_path, "r") as f:

            data = json.load(f)

        waypoints = np.array(
            data["waypoints"],
            dtype=np.float32
        )

        return waypoints

    def __getitem__(self, idx):

        image_path = self.images[idx]

        image = self.load_image(image_path)

        mask = self.load_mask(image_path.name)

        waypoints = self.load_waypoints(image_path.name)

        sample = {

            "image": image,

            "mask": mask,

            "waypoints": waypoints

        }

        if self.transforms is not None:

            sample = self.transforms(sample)

        return sample