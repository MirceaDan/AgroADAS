"""
AgroADAS Utilities

Author: Mircea Suceveanu

Utility functions used during training and evaluation.

"""

import random
import os

import cv2
import numpy as np
import torch

import matplotlib.pyplot as plt


############################################################
# RANDOM SEED
############################################################

def set_seed(seed=42):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    torch.backends.cudnn.deterministic = True

    torch.backends.cudnn.benchmark = False


############################################################
# CHECKPOINTS
############################################################

def save_checkpoint(model,
                    optimizer,
                    epoch,
                    loss,
                    filename):

    checkpoint = {

        "epoch": epoch,

        "model_state_dict": model.state_dict(),

        "optimizer_state_dict": optimizer.state_dict(),

        "loss": loss

    }

    torch.save(checkpoint, filename)

    print(f"[INFO] Saved checkpoint: {filename}")


############################################################

def load_checkpoint(model,
                    optimizer,
                    filename):

    checkpoint = torch.load(
        filename,
        map_location="cpu"
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    optimizer.load_state_dict(
        checkpoint["optimizer_state_dict"]
    )

    epoch = checkpoint["epoch"]

    loss = checkpoint["loss"]

    print(f"[INFO] Loaded checkpoint: {filename}")

    return epoch, loss


############################################################
# LOSS METER
############################################################

class AverageMeter:

    def __init__(self):

        self.reset()

    def reset(self):

        self.sum = 0
        self.count = 0
        self.avg = 0

    def update(self,
               value,
               n=1):

        self.sum += value * n

        self.count += n

        self.avg = self.sum / self.count


############################################################
# VISUALIZATION
############################################################

def overlay_mask(image,
                 mask,
                 alpha=0.4):

    image = image.copy()

    colors = np.array([

        [0, 0, 0],          # background

        [0, 255, 0],        # unplowed

        [139, 69, 19]       # plowed

    ])

    color_mask = colors[mask]

    output = cv2.addWeighted(

        image,

        1 - alpha,

        color_mask.astype(np.uint8),

        alpha,

        0

    )

    return output


############################################################

def draw_waypoints(image,
                   waypoints):

    image = image.copy()

    for x, y in waypoints:

        cv2.circle(

            image,

            (int(x), int(y)),

            6,

            (255, 0, 0),

            -1

        )

    return image


############################################################

def visualize_prediction(image,
                         mask,
                         waypoints):

    overlay = overlay_mask(

        image,

        mask

    )

    overlay = draw_waypoints(

        overlay,

        waypoints

    )

    return overlay


############################################################
# PLOTS
############################################################

def plot_losses(train_losses,
                val_losses):

    plt.figure(figsize=(8,5))

    plt.plot(train_losses,
             label="Train")

    plt.plot(val_losses,
             label="Validation")

    plt.xlabel("Epoch")

    plt.ylabel("Loss")

    plt.legend()

    plt.grid(True)

    plt.tight_layout()

    plt.show()


############################################################

def save_prediction(image,
                    filename):

    image = cv2.cvtColor(

        image,

        cv2.COLOR_RGB2BGR

    )

    cv2.imwrite(filename, image)


############################################################

def count_parameters(model):

    return sum(

        p.numel()

        for p in model.parameters()

        if p.requires_grad

    )


############################################################

def print_model_summary(model):

    params = count_parameters(model)

    print()

    print("=" * 50)

    print("AgroADAS Model Summary")

    print("=" * 50)

    print(f"Trainable parameters : {params:,}")

    print("=" * 50)

    print()

