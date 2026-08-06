"""
AgroADAS Training Script

Author:
    Mircea Suceveanu
"""

import os

import torch
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau

from model import AgroADAS
from losses import MultiTaskLoss

from dataset import AgroADASDataset
from transforms import *

from evaluate import evaluate

from utils import (
    set_seed,
    save_checkpoint,
    plot_losses,
    print_model_summary
)

import config


############################################################
# INITIALIZATION
############################################################

set_seed(config.SEED)

device = torch.device("cpu")

print(f"\nUsing device: {device}\n")

############################################################
# DATASETS
############################################################

train_dataset = AgroADASDataset(

    config.TRAIN_DIR,

    transforms=train_transforms

)

val_dataset = AgroADASDataset(

    config.VAL_DIR,

    transforms=val_transforms

)

############################################################
# DATALOADERS
############################################################

train_loader = DataLoader(

    train_dataset,

    batch_size=config.BATCH_SIZE,

    shuffle=True,

    num_workers=0,

    pin_memory=False

)

val_loader = DataLoader(

    val_dataset,

    batch_size=config.BATCH_SIZE,

    shuffle=False,

    num_workers=0,

    pin_memory=False

)

############################################################
# MODEL
############################################################

model = AgroADAS(

    num_classes=config.NUM_CLASSES

)

model.to(device)

print_model_summary(model)

############################################################
# LOSS
############################################################

criterion = MultiTaskLoss(
    lambda_seg=config.LAMBDA_SEG,
    lambda_wp=config.LAMBDA_WP,
    lambda_bc=config.LAMBDA_BC
)

############################################################
# OPTIMIZER
############################################################

optimizer = torch.optim.AdamW(

    model.parameters(),

    lr=config.LEARNING_RATE,

    weight_decay=config.WEIGHT_DECAY

)

############################################################
# SCHEDULER
############################################################

scheduler = ReduceLROnPlateau(

    optimizer,

    mode="min",

    factor=0.5,

    patience=5,

    verbose=True

)

############################################################
# TRAINING
############################################################

best_loss = float("inf")

train_losses = []

val_losses = []

for epoch in range(config.NUM_EPOCHS):

    print()

    print("="*60)

    print(f"Epoch {epoch+1}/{config.NUM_EPOCHS}")

    print("="*60)

    model.train()

    running_loss = 0.0

    for sample in train_loader:

        images = sample["image"].to(device)

        masks = sample["mask"].to(device)

        waypoints = sample["waypoints"].to(device)

        optimizer.zero_grad()

        pred_mask, pred_wp = model(images)

        loss = criterion(

            pred_mask,

            masks,

            pred_wp,

            waypoints

        )

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

    train_loss = running_loss / len(train_loader)

    train_losses.append(train_loss)

    ########################################################

    metrics = evaluate(

        model,

        val_loader,

        criterion,

        device

    )

    val_loss = metrics["loss"]

    val_losses.append(val_loss)

    ########################################################

    scheduler.step(val_loss)

    ########################################################

    print()

    print(f"Train Loss : {train_loss:.4f}")

    print(f"Val Loss   : {val_loss:.4f}")

    print(f"IoU        : {metrics['iou']:.4f}")

    print(f"Dice       : {metrics['dice']:.4f}")

    print(f"RMSE       : {metrics['rmse']:.2f}")

    ########################################################

    if val_loss < best_loss:

        best_loss = val_loss

        save_checkpoint(

            model,

            optimizer,

            epoch,

            best_loss,

            os.path.join(

                config.WEIGHTS_DIR,

                "best_model.pth"

            )

        )

############################################################
# FINISHED
############################################################

plot_losses(

    train_losses,

    val_losses

)

print()

print("Training finished.")