import pickle 
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torchvision.datasets import CIFAR10
import numpy as np
import cv2
from torch.utils.data import Dataset, DataLoader
import os
import random
from PIL import Image
import matplotlib.pyplot as plt
from tqdm import tqdm
import math

class DiffusionDataset(Dataset):
    def __init__(self, file_path:str, mode:str, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
        
        self.file_path = file_path
        if mode not in ["train", "test"]:
            raise ValueError(" Mode should be wither \"train\" or \"test\"")
        self.mode = mode
        
        with open(self.file_path,"rb") as f:
            data = pickle.load(f)
      
        self.transform  = transforms.Compose([
            transforms.ToTensor(), # Image is scaled between 0 and 1
            transforms.Resize(size=(32,32), antialias=False),
        ]) # Input Range : [-1,+1]
                
        self.x = data[f"x_{self.mode}"]
        if self.x.ndim == 3:
            self.x = np.expand_dims(self.x,axis=-1)
            self.transform.transforms.append(transforms.Normalize((0.5),(0.5)))
        else:
            self.transform.transforms.append(transforms.Normalize((0.5,0.5,0.5),(0.5,0.5,0.5))) # ( image - 0.5 ) / 0.5
        self.y = data[f"y_{self.mode}"] 
        del data
                        
        self.val_multiple = 20
        self.bin_size = 1.0 / self.val_multiple
        
    def forward_process(self, image_tensor,t):
        noise = torch.randn_like(image_tensor)
        noisy_image = (1-t)*image_tensor + t*noise
        return noisy_image, noise

    def __len__(self):
        if self.mode == "test":
            return self.x.shape[0]*self.val_multiple
        return self.x.shape[0]
    
    def __getitem__(self, idx):
        if self.mode == "test":
            bin_idx = idx % self.val_multiple
            bin_start = bin_idx * self.bin_size
            bin_end = bin_start + self.bin_size
            t = np.random.uniform(bin_start, bin_end)
        else:
            t = np.random.uniform(low=0.000001,high=1.0)

        original_image = self.transform(self.x[idx])
        noisy_image, noise = self.forward_process(original_image ,t)
        return noisy_image, noise, original_image,t , self.y[idx]


def display_images(data):
    # data is (B,C,H,W)
    data = (data+1)/2
    data = torch.clip(data,min=0.0,max=1.0)
    data = torch.permute(data,dims=[0,2,3,1]).cpu().numpy()
    
    fig, axes = plt.subplots(nrows=4, ncols=4)
    axes = axes.flatten()
    
    for i in range(data.shape[0]):
        image = data[i]
        
        axes[i].imshow(image)
    
    plt.tight_layout()
    plt.show()    

if __name__ == "__main__":
    
    
    train_dataset = DiffusionDataset(file_path="cifar10_data.pkl",
                                     mode="train")
    
    train_dataloader = DataLoader(train_dataset,batch_size=16,shuffle=True,num_workers=12)
    
    for i,batch in tqdm(enumerate(train_dataloader)):
        display_images(batch[0])
        break
    
