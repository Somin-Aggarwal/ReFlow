import torch
import torch.nn as nn
from torch.optim import AdamW
import os 
from dataloader import DiffusionDataset
from torch.utils.data import DataLoader
from my_model import UNet, UNet_conditional
import argparse
from tqdm import tqdm
import torch.optim.lr_scheduler as lr_scheduler
from my_utils import save_checkpoint, label_converter
import random
import numpy as np

# --- DDP Imports ---
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler

def setup_ddp():
    """Initializes the distributed process group."""
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    global_rank = int(os.environ["RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    return device, local_rank, global_rank

def cleanup_ddp():
    dist.destroy_process_group()

def train(config, resume, weights_path):
    # 1. Initialize DDP
    device, local_rank, global_rank = setup_ddp()

    if global_rank == 0:
        os.makedirs(config["logging"]["weights_dir"], exist_ok=True)

    seed = config["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # 2. Datasets
    train_dataset = DiffusionDataset(
        file_path=config["train_file_path"],
        mode="train",
    )
    val_dataset = DiffusionDataset(
        file_path=config["val_file_path"],
        mode="test",
    )

    # 3. Distributed Samplers
    train_sampler = DistributedSampler(train_dataset, shuffle=config["training"]["shuffle"])
    val_sampler = DistributedSampler(val_dataset, shuffle=False)

    # 4. DataLoaders (Remove shuffle=True, use sampler instead)
    train_loader = DataLoader(
        train_dataset,
        batch_size=config["training"]["batch_size"], # Note: This is now batch size PER GPU
        sampler=train_sampler,
        num_workers=config["num_workers"],
        pin_memory=True,
        drop_last=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config["training"]["batch_size"],
        sampler=val_sampler,
        num_workers=config["num_workers"],
        pin_memory=True,
    )

    # 5. Model Setup
    mcfg = config["model"]
    model = UNet_conditional(
        img_ch=mcfg["img_ch"],
        base_ch=mcfg["base_ch"],
        ch_mul=mcfg["ch_mul"],
        attn=mcfg["attn"],
        n_resblocks=mcfg["n_resblocks"],
        tdim=mcfg["tdim"],
        n_classes=config["n_classes"]
    ).to(device)

    optimizer = AdamW(model.parameters(), lr=config["training"]["learning_rate"])
    criterion = nn.MSELoss()

    epochs = config["training"]["epochs"]
    warmup_epochs = min(config["training"]["warmup_epochs"], epochs - 1)

    warmup_scheduler = lr_scheduler.LinearLR(
        optimizer, start_factor=1e-6, end_factor=1.0, total_iters=warmup_epochs
    )

    cosine_scheduler = lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=epochs - warmup_epochs,
        eta_min=config["training"]["eta_min"],
    )
    
    scheduler = lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, cosine_scheduler],
        milestones=[warmup_epochs],
    )

    start_epoch = 0
    
    # 6. Load Weights BEFORE wrapping in DDP
    if resume:
        # map_location to the specific GPU
        weights_dict = torch.load(weights_path, map_location=device)
        model.load_state_dict(weights_dict['model_state_dict'])
        optimizer.load_state_dict(weights_dict['optimizer_state_dict'])
        scheduler.load_state_dict(weights_dict['scheduler_state_dict'])
        start_epoch = weights_dict['epoch'] + 1

    # 7. Wrap Model in DDP
    model = DDP(model, device_ids=[local_rank])

    best_val_loss = float("inf")
    null_idx = config["n_classes"]

    # Only show main progress bar on Rank 0
    epoch_iter = range(start_epoch, epochs)
    if global_rank == 0:
        epoch_iter = tqdm(epoch_iter, desc="Epochs")

    for epoch in epoch_iter:
        # 8. CRITICAL: Set sampler epoch so data is shuffled differently each time
        train_sampler.set_epoch(epoch)
        
        model.train()
        epoch_loss = 0.0
        
        # Only show inner progress bar on Rank 0
        train_iterator = train_loader
        if global_rank == 0:
            train_iterator = tqdm(train_loader, desc=f"Training Epoch {epoch+1}", leave=False)
            
        for i, (noisy_image, actual_noise, orig_image, time, labels) in enumerate(train_iterator):
            noisy_image = noisy_image.to(device)
            actual_noise = actual_noise.to(device)
            orig_image = orig_image.to(device)
            time = time.to(torch.float32).to(device)
            labels = labels.to(device)

            train_labels = label_converter(labels=labels,
                                           null_idx=null_idx,
                                           unconditional_percentage=config["uncond_per"],
                                           batch_size=noisy_image.shape[0], # Use dynamic batch size
                                           device=device)
            
            optimizer.zero_grad()
            predicted_velocity = model(noisy_image, time, train_labels)
            target_velocity = actual_noise - orig_image
            
            loss = criterion(predicted_velocity, target_velocity)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            
            if global_rank == 0:
                current_lr = optimizer.param_groups[0]['lr']
                train_iterator.set_postfix(loss=loss.item(), avg_loss=epoch_loss/(i+1), lr=current_lr)

        scheduler.step()

        # Validation
        if (epoch + 1) % config["logging"]["validate_every_epoch"] == 0 or epoch == epochs - 1:
            model.eval()
            val_loss = torch.tensor(0.0).to(device) # Must be tensor for all_reduce
            
            with torch.no_grad():
                for noisy_image, actual_noise, orig_image, time, labels in val_loader:
                    noisy_image = noisy_image.to(device)
                    actual_noise = actual_noise.to(device)
                    orig_image = orig_image.to(device)
                    time = time.to(torch.float32).to(device)
                    labels = labels.to(device)

                    pred_vel = model(noisy_image, time, labels)
                    target_vel = actual_noise - orig_image
                    val_loss += criterion(pred_vel, target_vel)

            # 9. Sync validation loss across all GPUs
            dist.all_reduce(val_loss, op=dist.ReduceOp.SUM)
            val_loss = val_loss.item() / (len(val_loader) * dist.get_world_size())

            if global_rank == 0:
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    save_checkpoint(
                        "best_model.pt",
                        model.module.state_dict(), # 10. Save module state dict to drop "module." prefix
                        optimizer.state_dict(),
                        scheduler.state_dict(),
                        epoch,
                        i,
                        val_loss,
                        config,
                        config["logging"]["weights_dir"],
                    )
                    print(f"\nVal loss : {val_loss} | BEST MODEL")
                else:
                    print(f"\nVal loss : {val_loss}")

        # Epoch checkpoint (Only Rank 0 saves)
        if global_rank == 0 and (epoch + 1) % config["logging"]["save_every_n_epochs"] == 0:
            save_checkpoint(
                f"epoch{epoch+1}.pt",
                model.module.state_dict(),
                optimizer.state_dict(),
                scheduler.state_dict(),
                epoch,
                i,
                epoch_loss / len(train_loader),
                config,
                config["logging"]["weights_dir"],
            )
            
    cleanup_ddp()

if __name__ == "__main__":
    resume = False
    weights_path = None
    
    if resume:
        # Note: You might need to adjust map_location here if loading on single GPU first,
        # but since we only need the config dictionary, CPU is fine.
        config = torch.load(weights_path, map_location='cpu')['training_config']
    else:
        config = {
            "train_file_path": "cifar10_data.pkl",
            "val_file_path": "cifar10_data.pkl",
            "num_workers": 4, # Reduced to prevent thread overloading per GPU
            "n_classes": 10,
            "uncond_per" : 0.15, 

            "model": {
                "img_ch" : 3,
                "base_ch": 128,
                "ch_mul": [1, 2, 2, 2],
                "attn": [1],
                "n_resblocks": 2,
                "tdim": 512,
            },

            "training": {
                "learning_rate": 2e-4,
                "epochs": 500,
                "batch_size": 8, # Effective batch size is now 8 * 2 (GPUs) = 16
                "shuffle": True,
                "warmup_epochs": 20,
                "eta_min": 4e-6,
            },

            "logging": {
                "save_every_n_epochs": 75,
                "validate_every_epoch": 25,
                "weights_dir": "cifar_flow",
            },
            
            # Removed "device" hardcoding since it's dynamically set per GPU now
            "seed": 42,
        }
    
    # Only print config on master node
    if int(os.environ.get("RANK", 0)) == 0:
        print(config)
        
    train(config, resume, weights_path)