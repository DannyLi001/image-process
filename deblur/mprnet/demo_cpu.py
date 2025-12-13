import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""   # 禁用 GPU，强制使用 CPU

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image
from runpy import run_path
from skimage import img_as_ubyte
from collections import OrderedDict
from natsort import natsorted
from glob import glob
import cv2
import argparse

parser = argparse.ArgumentParser(description='Demo MPRNet')
parser.add_argument('--input_dir', default='./samples/input/', type=str, help='Input images')
parser.add_argument('--result_dir', default='./samples/output/', type=str, help='Directory for results')
parser.add_argument('--task', default='Deblurring', required=False, type=str, help='Task to run', choices=['Deblurring', 'Denoising', 'Deraining'])

args = parser.parse_args()

def save_img(filepath, img):
    cv2.imwrite(filepath, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

def load_checkpoint(model, weights):
    # 强制映射到 CPU
    checkpoint = torch.load(weights, map_location="cpu")
    try:
        model.load_state_dict(checkpoint["state_dict"])
    except:
        state_dict = checkpoint["state_dict"]
        new_state_dict = OrderedDict()
        for k, v in state_dict.items():
            name = k[7:]   # remove "module."
            new_state_dict[name] = v
        model.load_state_dict(new_state_dict)

device = torch.device("cpu")

task    = args.task
inp_dir = args.input_dir
out_dir = args.result_dir

os.makedirs(out_dir, exist_ok=True)

files = natsorted(
    glob(os.path.join(inp_dir, '*.jpg')) +
    glob(os.path.join(inp_dir, '*.JPG')) +
    glob(os.path.join(inp_dir, '*.png')) +
    glob(os.path.join(inp_dir, '*.PNG'))
)

if len(files) == 0:
    raise Exception(f"No files found at {inp_dir}")

# 加载模型
load_file = run_path(os.path.join(task, "MPRNet.py"))
model = load_file['MPRNet']()
model = model.to(device)

weights = os.path.join(task, "pretrained_models", "model_" + task.lower() + ".pth")
load_checkpoint(model, weights)
model.eval()

img_multiple_of = 16

for file_ in files:
    img = Image.open(file_).convert('RGB')
    input_ = TF.to_tensor(img).unsqueeze(0).to(device)    # 放到 CPU

    # Pad 到 8 的倍数
    h, w = input_.shape[2], input_.shape[3]
    H = ((h + img_multiple_of) // img_multiple_of) * img_multiple_of
    W = ((w + img_multiple_of) // img_multiple_of) * img_multiple_of
    padh = H - h if h % img_multiple_of != 0 else 0
    padw = W - w if w % img_multiple_of != 0 else 0
    input_ = F.pad(input_, (0, padw, 0, padh), 'reflect')

    # 推理
    with torch.no_grad():
        restored = model(input_)
    restored = restored[0]
    restored = torch.clamp(restored, 0, 1)

    # 去 Pad
    restored = restored[:, :h, :w]

    # 转换成图像
    restored = restored[0]                   # (C, H, W)
    restored = restored.permute(1, 2, 0)     # (H, W, C)
    restored = restored.cpu().numpy()
    restored = img_as_ubyte(restored)

    f = os.path.splitext(os.path.split(file_)[-1])[0]
    save_img(os.path.join(out_dir, f + '.png'), restored)

print(f"Files saved at {out_dir}")
