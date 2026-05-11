"""
Downloads CIFAR-10 via torchvision and saves it as cifar10_data.pkl,
the format expected by dataloader.py.
"""
import pickle
import numpy as np
from torchvision.datasets import CIFAR10

def main():
    print("Downloading CIFAR-10...")
    train = CIFAR10(root="./cifar10_raw", train=True,  download=True)
    test  = CIFAR10(root="./cifar10_raw", train=False, download=True)

    data = {
        "x_train": train.data,             # (50000, 32, 32, 3) uint8
        "y_train": np.array(train.targets),
        "x_test":  test.data,              # (10000, 32, 32, 3) uint8
        "y_test":  np.array(test.targets),
    }

    out_path = "cifar10_data.pkl"
    with open(out_path, "wb") as f:
        pickle.dump(data, f)

    print(f"Saved {out_path}")
    print(f"  train: {data['x_train'].shape}, test: {data['x_test'].shape}")

if __name__ == "__main__":
    main()
