import torch
import os
import torch.multiprocessing as mp
from tqdm import tqdm
from my_model import UNet_conditional

def generate_worker(rank, world_size):
    """
    This function runs independently on each GPU.
    `rank` is the GPU ID (0 or 1).
    """
    device = torch.device(f"cuda:{rank}")
    print(f"[GPU {rank}] Initializing...")

    # --- Configuration ---
    save_dir = "reflow_dataset"
    os.makedirs(save_dir, exist_ok=True)
    
    num_classes = 10
    samples_per_class = 8000
    batch_size = 128
    num_steps = 200
    cfg_scale = 3.0
    null_class_id = 10

    # Descending: t=1 (noise) → t=0 (data), matching the training convention
    # where t=0 is data and t=1 is noise.
    time_steps = torch.linspace(1.0, 0.0, num_steps + 1, device=device)
    weights_path = "cifar_flow/best_model.pt"
    
    # --- Load Weights & Config directly to this specific GPU ---
    weights = torch.load(weights_path, map_location=device)
    config = weights['training_config']
    mcfg = config['model']

    # --- Initialize Model ---
    model = UNet_conditional(
        img_ch=mcfg['img_ch'],
        base_ch=mcfg['base_ch'],
        ch_mul=mcfg['ch_mul'],
        attn=mcfg['attn'],
        n_resblocks=mcfg['n_resblocks'],
        tdim=mcfg['tdim'],
        n_classes=config['n_classes']
    ).to(device)

    model.load_state_dict(weights["model_state_dict"])
    model.eval()

    # --- Workload Splitting ---
    # Rank 0 gets [0, 2, 4, 6, 8], Rank 1 gets [1, 3, 5, 7, 9]
    classes_for_this_gpu = list(range(num_classes))[rank::world_size]
    
    with torch.no_grad():
        for class_idx in classes_for_this_gpu:
            
            class_z0_list = []
            class_z1_list = []
            class_labels_list = []
            
            num_batches = samples_per_class // batch_size
            
            # Using position=rank keeps the tqdm progress bars from writing over each other
            for b in tqdm(range(num_batches), desc=f"GPU {rank} | Class {class_idx}", position=rank, leave=True):
                
                y_cond = torch.full((batch_size,), class_idx, device=device, dtype=torch.long)
                y_uncond = torch.full((batch_size,), null_class_id, device=device, dtype=torch.long)
                
                z0 = torch.randn(batch_size, 3, 32, 32, device=device)
                z_t = z0.clone()
                
                for i in range(num_steps):
                    t_curr = time_steps[i]       # descends: 1.0 → ~0
                    t_next = time_steps[i + 1]
                    dt = t_curr - t_next          # positive backward step size

                    z_in = torch.cat([z_t, z_t], dim=0)
                    t_in = torch.full((2 * batch_size,), t_curr.item(), device=device)
                    y_in = torch.cat([y_cond, y_uncond], dim=0)

                    v_preds = model(z_in, t_in, y_in)
                    v_cond, v_uncond = v_preds.chunk(2, dim=0)

                    v_cfg = v_uncond + cfg_scale * (v_cond - v_uncond)

                    z_t = z_t - v_cfg * dt
                
                z1 = torch.clamp(z_t, min=-1.0, max=1.0)
                
                # Move to CPU immediately to free VRAM
                class_z0_list.append(z0.cpu())
                class_z1_list.append(z1.cpu())
                class_labels_list.append(y_cond.cpu())
                
            # --- Save the Chunk ---
            final_z0 = torch.cat(class_z0_list, dim=0)
            final_z1 = torch.cat(class_z1_list, dim=0)
            final_labels = torch.cat(class_labels_list, dim=0)
            
            class_dict = {
                "z0": final_z0,
                "z1": final_z1,
                "labels": final_labels
            }
            
            torch.save(class_dict, os.path.join(save_dir, f"class_{class_idx}.pt"))
            print(f"\n[GPU {rank}] Successfully saved class_{class_idx}.pt")

if __name__ == "__main__":
    # Required for safe multiprocessing in PyTorch
    mp.set_start_method('spawn')
    
    world_size = 2 # Number of GPUs
    print(f"Starting Reflow Generation on {world_size} GPUs...")
    
    # Spawn 1 process per GPU. 
    # The 'worker' function is called as: worker(rank, world_size)
    mp.spawn(generate_worker, args=(world_size,), nprocs=world_size, join=True)
    
    print("\nAll GPUs finished. Reflow Dataset Generation Complete!")