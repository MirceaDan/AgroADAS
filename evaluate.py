"""
AgroADAS Evaluation

Author: Mircea Suceveanu

Evaluation metrics and validation loop.

"""

import numpy as np
import torch

from tqdm import tqdm


############################################################
# IoU
############################################################

def compute_iou(pred_mask,
                gt_mask,
                num_classes=2):

    ious = []

    pred_mask = pred_mask.cpu().numpy()
    gt_mask = gt_mask.cpu().numpy()

    for cls in range(num_classes):

        pred = pred_mask == cls
        gt = gt_mask == cls

        intersection = np.logical_and(pred, gt).sum()

        union = np.logical_or(pred, gt).sum()

        if union == 0:

            continue

        ious.append(intersection / union)

    if len(ious) == 0:

        return 0.0

    return np.mean(ious)


############################################################
# Dice
############################################################

def compute_dice(pred_mask,
                 gt_mask,
                 num_classes=2):

    dices = []

    pred_mask = pred_mask.cpu().numpy()
    gt_mask = gt_mask.cpu().numpy()

    for cls in range(num_classes):

        pred = pred_mask == cls
        gt = gt_mask == cls

        intersection = np.logical_and(pred, gt).sum()

        denominator = pred.sum() + gt.sum()

        if denominator == 0:

            continue

        dice = (2.0 * intersection) / denominator

        dices.append(dice)

    if len(dices) == 0:

        return 0.0

    return np.mean(dices)


############################################################
# Waypoint RMSE
############################################################

def compute_waypoint_rmse(pred_wp,
                          gt_wp):

    pred_wp = pred_wp.cpu().numpy()

    gt_wp = gt_wp.cpu().numpy()

    mse = np.mean((pred_wp - gt_wp) ** 2)

    return np.sqrt(mse)


############################################################
# Evaluation Loop
############################################################

def evaluate(model,
             dataloader,
             criterion,
             device):

    model.eval()

    running_loss = 0.0

    running_iou = 0.0

    running_dice = 0.0

    running_rmse = 0.0

    total = 0

    with torch.no_grad():

        for sample in tqdm(dataloader):

            images = sample["image"].to(device)

            masks = sample["mask"].to(device)

            waypoints = sample["waypoints"].to(device)

            pred_mask, pred_wp = model(images)

            loss = criterion(

                pred_mask,

                masks,

                pred_wp,

                waypoints

            )

            running_loss += loss.item()

            pred_classes = torch.argmax(

                pred_mask,

                dim=1

            )

            batch_size = images.size(0)

            total += batch_size

            for i in range(batch_size):

                running_iou += compute_iou(

                    pred_classes[i],

                    masks[i]

                )

                running_dice += compute_dice(

                    pred_classes[i],

                    masks[i]

                )

                running_rmse += compute_waypoint_rmse(

                    pred_wp[i],

                    waypoints[i]

                )

    metrics = {

        "loss":

            running_loss / len(dataloader),

        "iou":

            running_iou / total,

        "dice":

            running_dice / total,

        "rmse":

            running_rmse / total

    }

    return metrics