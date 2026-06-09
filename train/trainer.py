"""
Training framework
"""
import torch
import torch.distributed as dist
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm


def train_epoch(cfg, model, dataloader, optimizer, scheduler, loss_fn, epoch, client_idx):
    """
    Train one epoch for a client.

    Args:
        cfg: Configuration
        model: DDP-wrapped model
        dataloader: Training dataloader
        optimizer: Optimizer
        scheduler: Learning rate scheduler
        loss_fn: Loss function
        epoch: Current epoch
        client_idx: Client index

    Returns:
        mean_loss: Average loss for this epoch
    """
    model.train()
    scaler = GradScaler()

    device = torch.device(f'cuda:{cfg.local_rank}')
    total_loss = 0.0
    num_batches = 0

    progress_bar = tqdm(dataloader, disable=(cfg.local_rank != 0))

    for batch in progress_bar:
        data = batch['image'].to(device)
        target = batch['mask'].to(device)

        with autocast(enabled=True):
            optimizer.zero_grad()

            # Forward pass
            output, g_feat, l_feat, out_global = model(data, get_features=True)

            # Compute loss
            loss = loss_fn(output, target, out_global=out_global)

            # Backward pass
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            scaler.step(optimizer)
            scaler.update()

            scheduler.step()

        total_loss += loss.item()
        num_batches += 1

        if cfg.local_rank == 0:
            progress_bar.set_description(
                f"Client {client_idx} | Loss: {loss.item():.4f}"
            )

    return total_loss / max(num_batches, 1)


def train_federated(cfg, global_model, client_models, train_loaders,
                    optimizers, schedulers, loss_fns, aggregation_fn):
    """
    Main federated training loop.

    Full implementation upon acceptance.
    """
    for epoch in range(cfg.epochs):
        # Train each client
        for idx in range(cfg.client_num):
            train_loaders[idx].sampler.set_epoch(epoch)
            loss = train_epoch(
                cfg, client_models[idx], train_loaders[idx],
                optimizers[idx], schedulers[idx], loss_fns[idx],
                epoch, idx
            )
            if cfg.local_rank == 0:
                print(f"Epoch {epoch} | Client {idx} | Loss: {loss:.4f}")

            torch.cuda.empty_cache()

        # Federated aggregation
        global_model, client_models = aggregation_fn(
            cfg, global_model, client_models, epoch
        )

        dist.barrier()
