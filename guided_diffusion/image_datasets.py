import math
import random
import glob
import os
from PIL import Image
import blobfile as bf
#from mpi4py import MPI
import numpy as np
from torch.utils.data import DataLoader, Dataset
import torch as th


def _list_ct_files(data_dir):
    
    img_data_dir = data_dir
    img_jpg_files = glob.glob(os.path.join(img_data_dir, '*.png'))
    img_results = []
    for file in img_jpg_files:
        img_results.append(file)
    return img_results


def _list_npy_files(data_dir):
    
    img_data_dir = data_dir
    img_raw_files = glob.glob(os.path.join(img_data_dir, '*.npy'))
    img_results = []
    for file in img_raw_files:
        img_results.append(file)
    return img_results


def normalize_image(img):
   
    if not isinstance(img, np.ndarray):
        raise ValueError("输入图像必须是 NumPy 数组")
    
    if img.ndim != 2:
        raise ValueError("输入图像必须是二维数组")
    
    min_val = np.min(img)
    max_val = np.max(img)

   
    if max_val == min_val:
        return np.zeros_like(img)
    
    normalized_img = (img - min_val) / (max_val - min_val)
    return normalized_img



class CL_img_Dataset(Dataset):
    def __init__(self, image_paths,bad_image_paths,image_size):
        self.image_paths = image_paths
        self.bad_image_paths = bad_image_paths
        self.image_size = image_size

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        
        bad_path = self.bad_image_paths[idx]
      
        img_data = np.array(Image.open(img_path)).astype(np.float32).reshape(self.image_size, self.image_size)
        bad_img_data = np.array(Image.open(bad_path)).astype(np.float32).reshape(self.image_size, self.image_size)

       
        img_data = normalize_image(img_data)
        bad_img_data = normalize_image(bad_img_data)

        img_data = img_data[None, :, :].astype(np.float32)
        bad_img_data = bad_img_data[None, :, :].astype(np.float32)

        return img_data, bad_img_data, bad_path 

def load_CL_IMG_data(
        *,
        data_dir1,
        data_dir2,
        batch_size,
        image_size,
        mode
):
    if not data_dir1:
        raise ValueError("data directory exit Error !!!!!!!!" + data_dir1)
    if not data_dir2:
        raise ValueError("data directory exit Error !!!!!!!!" + data_dir2)
    
    img_files = _list_ct_files(data_dir1)
    bad_img_files = _list_ct_files(data_dir2)

    ct_dataset = CL_img_Dataset(image_paths=img_files,
                                bad_image_paths = bad_img_files,
                                image_size=image_size
                                )
    total_samples = len(ct_dataset)
    print("Dataset size:", total_samples)
    loader = DataLoader(
        ct_dataset,
        batch_size=batch_size,
        shuffle=True
    )
    
    if mode == 'train':
        while True:
            yield from loader
    elif mode == 'test':
        yield from loader
