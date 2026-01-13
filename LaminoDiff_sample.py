import os
os.environ['KMP_DUPLICATE_LIB_OK']='True'
from PIL import Image, ImageDraw, ImageFont
import pandas as pd
import argparse
import os
import cv2
from skimage.metrics import peak_signal_noise_ratio as psnr,structural_similarity as ssim,mean_squared_error as mse
from functools import partial

import numpy as np
import torch as th
import csv

from guided_diffusion import logger
from guided_diffusion.image_datasets import load_CL_IMG_data
from guided_diffusion.script_util import (
    add_dict_to_argparser,
    args_to_dict, CL_IMG_create_model_and_diffusion,
)


def normalize_image(img, global_min=None, global_max=None):
    if not isinstance(img, np.ndarray):
        raise ValueError("输入图像必须是 NumPy 数组")
    if img.ndim != 2:
        raise ValueError("输入图像必须是二维数组")

    min_val = np.min(img) if global_min is None else global_min
    max_val = np.max(img) if global_max is None else global_max

    if max_val == min_val:
        return np.zeros_like(img)
    return (img - min_val) / (max_val - min_val)

def indicate(img1,img2):
    if len(img1.shape) == 3:
        batch = img1.shape[0]
        psnr0 = np.zeros(batch)
        ssim0 = np.zeros(batch)
        mse0 = np.zeros(batch)
        for i in range(batch):
            t1= img1[i,...]/np.max(img1[i,...])
            t2= img2[i,...]/np.max(img2[i,...])
            psnr0[i,...] = psnr(t1,t2,data_range=1)
            ssim0[i,...] = ssim(t1,t2,data_range=1)
            mse0[i,...] = mse(t1,t2)
        return psnr0,ssim0,mse0
    else:
        img1 /= img1.max()
        img2 /= img2.max()
        psnr0 = psnr(img1,img2,data_range=1)
        ssim0 = ssim(img1,img2,data_range=1)
        mse0 = mse(img1,img2)
        return psnr0,ssim0,mse0


def main():

    args = create_argparser().parse_args()
    device = th.device(f"cuda:{args.gpu_id}" if th.cuda.is_available() else "cpu")
    th.cuda.set_device(args.gpu_id)


    logger.log("creating model and diffusion...")
    model, diffusion = CL_IMG_create_model_and_diffusion(
        **args_to_dict(args, 
                       [  
                            "image_size", "num_channels", "num_res_blocks", "num_heads",
                            "num_heads_upsample", "num_head_channels", "attention_resolutions",
                            "channel_mult", "dropout", "use_checkpoint", "use_scale_shift_norm",
                            "resblock_updown", "use_fp16", "use_new_attention_order", "learn_sigma",
                            "diffusion_steps", "noise_schedule", "timestep_respacing", "use_kl",
                            "predict_xstart", "rescale_timesteps", "rescale_learned_sigmas"
                        ]
        ),
        device=device,
    )

    model.load_state_dict(th.load(args.model_path, map_location=device))
    model.to(device)

    if args.use_fp16:
        model.convert_to_fp16()
    model.eval()

    logger.log("Sampling start...")

    data = load_CL_IMG_data(
        data_dir1=args.data_dir1,
        data_dir2=args.data_dir2,
        batch_size=args.batch_size,
        image_size=args.image_size,
        mode='test',
        )

    run_sampler = partial(diffusion.CL_IMG_sample_loop_test)

    os.makedirs("./result/re", exist_ok=True)
    os.makedirs("./result/ph", exist_ok=True)
    
    metrics_list = []

    for i, data_batch in enumerate(data):
       
        [_, bad_img, img_path] = data_batch
        print(img_path)
        img_name = img_path[0].split('\\mpcb\\')[1].split('.png')[0]
        print(img_name)

        img_bz = bad_img

        if isinstance(img_bz, np.ndarray):
            img_bz = th.from_numpy(img_bz).to(device)
        elif isinstance(img_bz, th.Tensor):
            img_bz = img_bz.to(device)
        else:
            raise TypeError(f"Unsupported type for sparse_bz: {type(img_bz)}")
        
        bad_img = bad_img.to(device)
        th.cuda.empty_cache()
        result_img = run_sampler(
            model=model,
            bad_img=bad_img,
            shape=bad_img.shape,
            slover_data=args.slover_data,
            img_bz=img_bz,
        )
        print('result_img',result_img.shape,result_img.min(),result_img.max()) 
        result_img = th.mean(result_img, 0, keepdim=True)
        result_img = np.squeeze(result_img.cpu().numpy())

        label_path = os.path.join(args.label_dir, f"{img_name}.png")
        img_GT = cv2.imread(label_path, cv2.IMREAD_GRAYSCALE)
        if img_GT is None:
            raise FileNotFoundError(f"标签图像未找到: {label_path}")
        img_GT_np = np.squeeze(img_GT.astype(np.float32))


        re_path = f"./result/re/{img_name}.png"

        cv2.imwrite(re_path, (normalize_image(result_img) * 255).astype(np.uint8))

        result_img_norm = normalize_image(result_img)
        img_GT_norm = normalize_image(img_GT_np)

        psnr, ssim, mse = indicate(result_img_norm[None,...], img_GT_norm[None,...])

        print("Img: {}  PSNR:{} SSIM:{} MSE:{}".format(img_name, np.round(psnr[:4], 3),
                                                        np.round(ssim[:5], 4),
                                                        np.round(1000 * mse[:4], 3)))
        

def create_argparser():

    defaults = dict(
        clip_denoised=False,
        use_ddim=False,
        gpu_id=0,
        label_dir="D:\\laminidiff\\mpcb",
        data_dir1="D:\\laminidiff\\mpcb",
        data_dir2="D:\\laminidiff\\mpcb",
        batch_size=1,  
        model_path=f"D:\\laminidiff\\checkpoints\\ema_img_0.9999_300000.pt",
        slover_data='no',  

        image_size=1024,
        num_channels=64,
        num_res_blocks=2,
        num_heads=4,
        num_heads_upsample=-1,
        num_head_channels=-1,
        attention_resolutions="16,8",
        channel_mult="",
        dropout=0.0,
        use_checkpoint=False,
        use_scale_shift_norm=True,
        resblock_updown=False,
        use_fp16=False,
        use_new_attention_order=False,
        learn_sigma=True,

        diffusion_steps=1000,
        noise_schedule="linear",
        timestep_respacing="ddim50",
        use_kl=False,
        predict_xstart=False,
        rescale_timesteps=False,
        rescale_learned_sigmas=False,
    )

    parser = argparse.ArgumentParser()
    add_dict_to_argparser(parser, defaults)
    return parser



if __name__ == "__main__":
    main()
