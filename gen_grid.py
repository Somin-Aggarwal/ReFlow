import argparse
import os
import torch
import torchvision
import numpy as np
from tqdm import tqdm
from my_model import UNet_conditional

CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

MODEL_PATHS = {
    "flow": "cifar_flow/best_model.pt",
    "2rf":  "cifar_2RF/best_model.pt",
}


def load_model(weights_path, device):
    weights = torch.load(weights_path, map_location=device)
    config = weights["training_config"]
    mcfg = config["model"]
    model = UNet_conditional(
        img_ch=mcfg["img_ch"],
        base_ch=mcfg["base_ch"],
        ch_mul=mcfg["ch_mul"],
        attn=mcfg["attn"],
        n_resblocks=mcfg["n_resblocks"],
        tdim=mcfg["tdim"],
        n_classes=config["n_classes"],
    ).to(device)
    model.load_state_dict(weights["model_state_dict"])
    model.eval()
    return model, config


def euler_sample(model, steps, class_label, n_classes, device, cfg_scale=3.0, n_samples=10, image_size=32):
    """Euler integration from t=1 (noise) to t=0 (data) with CFG."""
    null_idx = n_classes

    y_cond   = torch.full((n_samples,), class_label, dtype=torch.long, device=device)
    y_uncond = torch.full((n_samples,), null_idx,    dtype=torch.long, device=device)

    x_t = torch.randn(n_samples, 3, image_size, image_size, device=device)

    time_steps = torch.linspace(1.0, 0.0, steps + 1, device=device)

    with torch.no_grad():
        for i in range(steps):
            t_curr = time_steps[i]
            t_next = time_steps[i + 1]
            dt = t_curr - t_next

            t = t_curr.expand(n_samples)

            v_cond   = model(x_t, t, y_cond)
            v_uncond = model(x_t, t, y_uncond)
            v_cfg    = v_uncond + cfg_scale * (v_cond - v_uncond)

            x_t = x_t - dt * v_cfg

    return x_t


def generate_and_save_grid(model, n_classes, steps, device, save_path, cfg_scale=3.0):
    """Generate a 10x10 grid: 10 rows (classes) x 10 columns (samples)."""
    os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)

    all_rows = []
    for class_idx in tqdm(range(n_classes), desc=f"{os.path.basename(save_path)} ({steps} steps)"):
        row = euler_sample(model, steps, class_idx, n_classes, device, cfg_scale=cfg_scale)
        all_rows.append(row.cpu())

    images = torch.cat(all_rows, dim=0)           # [100, 3, 32, 32]
    images = (images.clamp(-1, 1) + 1) / 2.0      # [-1,1] -> [0,1]
    torchvision.utils.save_image(images, save_path, nrow=10, padding=2)
    print(f"Saved: {save_path}")
    return images


def generate_comparison(model_flow, model_2rf, n_classes, device, cfg_scale=3.0):
    """Flow@50 stacked above 2RF@50 with a white separator row."""
    print("\nGenerating comparison panel: Flow@50 vs 2RF@50...")

    grid_flow = generate_and_save_grid(
        model_flow, n_classes, steps=50, device=device,
        save_path="results/flow_50steps.png", cfg_scale=cfg_scale
    )
    grid_2rf = generate_and_save_grid(
        model_2rf, n_classes, steps=50, device=device,
        save_path="results/2rf_50steps.png", cfg_scale=cfg_scale
    )

    # Each grid is [100, 3, 32, 32]; make_grid returns [3, H, W]
    top    = torchvision.utils.make_grid(grid_flow, nrow=10, padding=2)
    bottom = torchvision.utils.make_grid(grid_2rf,  nrow=10, padding=2)

    # White separator (8px)
    sep = torch.ones(3, 8, top.shape[2])
    combined = torch.cat([top, sep, bottom], dim=1)

    save_path = "results/compare_flow_vs_2rf_50steps.png"
    torchvision.utils.save_image(combined, save_path)
    print(f"Saved: {save_path}")


def main():
    parser = argparse.ArgumentParser(description="Generate CIFAR-10 sample grids (10x10)")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--all",     action="store_true",  help="Run all 7 grids + comparison panel")
    group.add_argument("--compare", action="store_true",  help="Flow@50 vs 2RF@50 comparison panel only")
    group.add_argument("--model",   choices=["flow", "2rf"], help="Which model to use")
    parser.add_argument("--steps",  type=int, default=50,  help="Number of Euler steps (used with --model)")
    parser.add_argument("--cfg",    type=float, default=3.0, help="CFG guidance scale (default: 3.0)")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs("results", exist_ok=True)

    if args.all:
        model_flow, cfg_flow = load_model(MODEL_PATHS["flow"], device)
        model_2rf,  cfg_2rf  = load_model(MODEL_PATHS["2rf"],  device)
        n_classes = cfg_flow["n_classes"]

        # Flow matching at multiple step counts
        for steps in [1000, 500, 200, 100]:
            generate_and_save_grid(
                model_flow, n_classes, steps, device,
                save_path=f"results/flow_{steps}steps.png", cfg_scale=args.cfg
            )

        # Comparison panel (also saves flow_50steps.png and 2rf_50steps.png)
        generate_comparison(model_flow, model_2rf, n_classes, device, cfg_scale=args.cfg)

        # 2RF at 10 steps
        generate_and_save_grid(
            model_2rf, n_classes, steps=10, device=device,
            save_path="results/2rf_10steps.png", cfg_scale=args.cfg
        )

    elif args.compare:
        model_flow, cfg_flow = load_model(MODEL_PATHS["flow"], device)
        model_2rf,  _        = load_model(MODEL_PATHS["2rf"],  device)
        generate_comparison(model_flow, model_2rf, cfg_flow["n_classes"], device, cfg_scale=args.cfg)

    else:  # --model + --steps
        weights_path = MODEL_PATHS[args.model]
        model, config = load_model(weights_path, device)
        generate_and_save_grid(
            model, config["n_classes"], args.steps, device,
            save_path=f"results/{args.model}_{args.steps}steps.png",
            cfg_scale=args.cfg
        )


if __name__ == "__main__":
    main()
