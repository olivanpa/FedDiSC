"""
Evaluation framework
"""
import torch
from tqdm import tqdm
from monai.transforms import AsDiscrete


def evaluate(cfg, model, dataloader, dice_metrics, post_pred):
    """
    Evaluate model on validation set.

    Args:
        cfg: Configuration
        model: Model to evaluate
        dataloader: Validation dataloader
        dice_metrics: List of DiceMetric instances per class
        post_pred: Post-processing transform

    Returns:
        dice_scores: Per-class Dice scores
    """
    model.eval()
    device = torch.device(f'cuda:{cfg.local_rank}')

    with torch.no_grad():
        for batch in tqdm(dataloader, disable=(cfg.local_rank != 0)):
            data = batch['image'].to(device)
            target = batch['mask'].to(device)

            # Forward pass
            output = model(data)

            # Post-process predictions
            output = post_pred(output)

            # Update metrics for each class
            for i in range(cfg.task_num):
                dice_metrics[i](output[:, i+1:i+2], target[:, i+1:i+2])

    # Aggregate metrics
    dice_scores = []
    for i in range(cfg.task_num):
        dice_scores.append(dice_metrics[i].aggregate().item())
        dice_metrics[i].reset()

    return dice_scores


def get_post_transform(num_classes):
    """Get post-processing transform for predictions"""
    return AsDiscrete(argmax=True, to_onehot=num_classes)
