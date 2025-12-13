import os
import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim

def calculate_average_ssim(output_dir='output', gt_dir='gt'):
    # 支持的图片格式
    extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.tif')
    
    # 获取文件名列表
    output_files = [f for f in os.listdir(output_dir) if f.lower().endswith(extensions)]
    
    scores = []
    
    print(f"{'Filename':<30} | {'SSIM Score'}")
    print("-" * 45)

    for filename in output_files:
        path_out = os.path.join(output_dir, filename)
        path_gt = os.path.join(gt_dir, filename)
        
        # 1. 检查 GT 文件是否存在
        if not os.path.exists(path_gt):
            print(f"{filename:<30} | GT Image not found (Skipped)")
            continue
            
        # 2. 读取图片
        img_out = cv2.imread(path_out)
        img_gt = cv2.imread(path_gt)
        
        if img_out is None or img_gt is None:
            print(f"{filename:<30} | Error reading image")
            continue

        # 3. 尺寸对齐检查
        # 某些去模糊算法可能会轻微改变尺寸（边缘裁剪），SSIM要求尺寸必须完全一致
        if img_out.shape != img_gt.shape:
            # 策略：将 GT 缩放到 Output 的尺寸进行比较
            img_gt = cv2.resize(img_gt, (img_out.shape[1], img_out.shape[0]))

        # 4. 计算 SSIM
        # 将图片转为灰度计算是最标准的做法 (符合论文习惯)
        # 如果你想计算彩色SSIM，请注释掉下面两行转换代码，并在 ssim 函数中开启 channel_axis
        img_out_gray = cv2.cvtColor(img_out, cv2.COLOR_BGR2GRAY)
        img_gt_gray = cv2.cvtColor(img_gt, cv2.COLOR_BGR2GRAY)

        try:
            # skimage 新版本 (v0.19+) 使用 channel_axis
            # 如果是灰度图，不需要 channel_axis
            score = ssim(img_gt_gray, img_out_gray, data_range=255)
            
            # 如果你要算彩色(RGB) SSIM，使用下面的代码：
            # score = ssim(img_gt, img_out, channel_axis=2, data_range=255)
            
        except TypeError:
            # 兼容旧版本 skimage
            score = ssim(img_gt_gray, img_out_gray, data_range=255)

        scores.append(score)
        print(f"{filename:<30} | {score:.5f}")

    print("-" * 45)
    
    if scores:
        avg_ssim = np.mean(scores)
        print(f"Total Images: {len(scores)}")
        print(f"Average SSIM: {avg_ssim:.5f}")
    else:
        print("No matching images found to calculate SSIM.")

if __name__ == "__main__":
    # 确保路径存在
    if os.path.exists('output') and os.path.exists('gt'):
        calculate_average_ssim('output', 'gt')
    else:
        print("Error: Please make sure 'output' and 'gt' folders exist.")

    
    calculate_average_ssim('input', 'gt')