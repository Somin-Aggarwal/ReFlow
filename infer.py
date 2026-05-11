import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import torchvision
from my_model import UNet, UNet_conditional, DiffusionClassifier
from tqdm import tqdm

# --- 1. Device Setup ---
device = "cuda" if torch.cuda.is_available() else "cpu"

# --- 2. Load Weights and Config ---
# weights_path = "cifar_flow/best_model.pt"
weights_path = "cifar_2RF/best_model.pt"
# weights_path = "cifar_2RF/epoch50.pt"

weights = torch.load(weights_path, map_location=device)
config = weights['training_config']
print("Training Config:", config)
mcfg = config['model']

# --- 3. Initialize Model ---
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

# --- 4. Sampling Parameters ---
batch_size = 10
image_size = 32
steps = 10

# FIX: Range lqimit changed from 10001 to 1001 to ensure exactly `steps` (50) are created
time_steps = [i / 1000 for i in range(1, 1001, 1000 // steps)]
time_steps.append(0.9999)
time_steps_arr = np.array(time_steps) 

# Set up labels for unconditional generation (using the null class token)
null_idx = config["n_classes"]
null_labels = [null_idx for _ in range(batch_size)]
labels = [i for i in range(batch_size)]

# FIX: Moved label tensor creation outside the loop for efficiency
y_labels = torch.tensor(labels, dtype=torch.long, device=device)

# Initial noise
x_t = torch.randn(size=[batch_size, 3, image_size, image_size], device=device)

# FIX: Store intermediate results on the CPU to prevent GPU Out-Of-Memory errors
store_results = [x_t.cpu()] 

# --- 5. Diffusion Sampling Loop ---
# CRITICAL FIX: Wrapped in torch.no_grad() to prevent memory leaks
print(time_steps)
print(time_steps_arr[::-1])
reversed_arr = time_steps_arr[::-1]
with torch.no_grad():
    for i, time in tqdm(enumerate(reversed_arr), total=len(time_steps)-1):

        # Create t tensor of shape [batch_size]
        t = torch.full((batch_size,), time, device=device, dtype=torch.float32)

        # Predict velocity

        # Calculate time step difference (dt) using the reversed array so the
        # step size at each t matches the actual gap being traversed.
        if i != len(reversed_arr) - 1:
            pred_vel = model(x_t, t, y_labels)
            dt = reversed_arr[i] - reversed_arr[i + 1]  # positive backward step
        else:
            pred_vel = 0
            dt = 0
        
        # Update image
        x_t_new = x_t - dt * pred_vel
        x_t = x_t_new
        
        # Append CPU copy of the tensor
        store_results.append(x_t.cpu())

# --- 6. GIF Generation ---
# --- 6. Display GIF Animation (No Saving) ---
fig, ax = plt.subplots(figsize=(batch_size * 2.5, 3))
ax.axis('off')
plt.title("Diffusion Generation Process", pad=10)

ims = []
with torch.no_grad():
    for step_tensor in store_results:
        # Normalize and make grid
        normalized_tensor = (step_tensor.clamp(-1, 1) + 1) / 2.0
        grid = torchvision.utils.make_grid(normalized_tensor, nrow=batch_size, padding=2)
        
        # Convert to numpy (H, W, C)
        img_np = grid.permute(1, 2, 0).numpy()
        
        # Append frame
        im = ax.imshow(img_np, animated=True)
        ims.append([im])

# Create the animation
ani = animation.ArtistAnimation(fig, ims, interval=5, blit=True, repeat_delay=1000)

# Display the animation in the window/notebook
# Note: If you are in a Jupyter Notebook, you might need: 
# from IPython.display import HTML; HTML(ani.to_jshtml())
plt.show()


# --- 7. Plot the Final Generated Images ---
# Grab the very last tensor from our results list
final_tensor = store_results[-1]

with torch.no_grad():
    # Normalize the final images
    normalized_final = (final_tensor.clamp(-1, 1) + 1) / 2.0
    
    # Create a grid for the final images
    grid_final = torchvision.utils.make_grid(normalized_final, nrow=batch_size, padding=2)
    img_np_final = grid_final.permute(1, 2, 0).numpy()

# Plot the final results in a new figure
fig2, ax2 = plt.subplots(figsize=(batch_size * 2.5, 3))
ax2.axis('off')
plt.title(f"Final Generated Images (Step {steps})", pad=10)
ax2.imshow(img_np_final)

plt.show()