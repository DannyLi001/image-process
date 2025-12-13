import torch
import glob
import numpy as np
#from ignite.metrics import PSNR
from tqdm import tqdm
import cv2
import math
from skimage.metrics import structural_similarity as ssim
from sklearn.metrics import mean_squared_error as mse
import argparse
import os
import torchmetrics

parser = argparse.ArgumentParser(description='Evaluation')
parser.add_argument("--images_path1", type=str, default="expert_a_testing_set", help="input path of the GT set")
parser.add_argument("--images_path2", type=str, default="predicted_images", help="input path of the corrected images")
parser.add_argument("--metric", type=str, default="all", help="which metrich would you like to calculate? Options: [PSNR, L1, L2, SSIM]")
args = parser.parse_args()

"""
GT_A = sorted(glob.glob("../dataset/exposure/test/expert_a_testing_set/*"))
GT_B = sorted(glob.glob("../dataset/exposure/test/expert_b_testing_set/*"))
GT_C = sorted(glob.glob("../dataset/exposure/test/expert_c_testing_set/*"))
GT_D = sorted(glob.glob("../dataset/exposure/test/expert_d_testing_set/*"))
GT_E = sorted(glob.glob("../dataset/exposure/test/expert_e_testing_set/*"))
"""

# --- Custom Filename Mapping for Correct GT Matching ---
def map_files(gt_dir, pred_dir):
    """
    Matches predicted images to ground truth images based on Scene ID.
    Handles N-to-1 mapping (e.g., img1_1, img1_2, img1_3 all map to img1_gt).
    """
    # 1. Index all Ground Truth files by their filename for fast lookup
    gt_map = {os.path.basename(f): f for f in glob.glob(os.path.join(gt_dir, "*"))}
    
    paired_files = []
    
    # 2. Iterate through all predicted images
    pred_files = glob.glob(os.path.join(pred_dir, "*"))
    
    for pred_path in pred_files:
        if os.path.isdir(pred_path): continue
            
        pred_filename = os.path.basename(pred_path)
        
        # Skip unrelated files (e.g., text files, real_A inputs saved by GAN)
        if not pred_filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            continue
        if "real" in pred_filename or "input" in pred_filename:
            continue
            
        # 3. Parse Scene ID
        # Example: "img1_1_fake_B.png" -> remove suffix -> "img1_1" -> split -> "img1"
        clean_name = pred_filename.replace('_fake_B', '').replace('_fake', '')
        name_no_ext = os.path.splitext(clean_name)[0]
        
        parts = name_no_ext.split('_')
        scene_id_part = parts[0] # e.g., "img1"
        
        # 4. Find matching GT
        # We try common GT naming patterns used in your project
        possible_gt_names = [
            f"{scene_id_part}_gt.jpg",  # img1_gt.jpg
            f"{scene_id_part}.jpg",     # img1.jpg
            f"{scene_id_part}_gt.png",
            f"{scene_id_part}.png"
        ]
        
        found = False
        for gt_name in possible_gt_names:
            if gt_name in gt_map:
                paired_files.append((gt_map[gt_name], pred_path))
                found = True
                break
        
        if not found:
            # Fallback: Try to find a file that starts with the scene ID
            # This helps if GT is named slightly differently (e.g. img1_HighRes.jpg)
            for gt_name in gt_map:
                if gt_name.startswith(scene_id_part):
                     paired_files.append((gt_map[gt_name], pred_path))
                     found = True
                     break
            
            if not found:
                print(f"Warning: No GT found for {pred_filename}")

    return paired_files

def calculate_PSNR(MSE, MAX_pixel = 255.0, torch_version=False):
	"""
		PSNR implementation
		MSE: Calculated mean squared error
		MAX_pixel: The maximum possible pixel value
	"""
	if torch_version:
		return torchmetrics.functional.peak_signal_noise_ratio(image1, image2)
	else:
		return 20 * math.log10(MAX_pixel / math.sqrt(MSE))

def L1_distance(image1, image2):
	return np.average(np.abs(image1 - image2))

def L2_distance(image1, image2):
	# The MSE function requires 1D or single channel inputs, hence the channel-wise calculation
	return (mse(image1[:,:,0], image2[:,:,0]) + mse(image1[:,:,1], image2[:,:,1]) + mse(image1[:,:,2], image2[:,:,2])) / 3

def calculate_SSIM(image1, image2, data_range=2, multichannel=True, torch_version=False):
	"""
		data_range: the absolute difference between the maximum possible pixel value and the minimum possible pixel value.
		multichannel: whether the image has multichannel.
	"""
	if torch_version:
		return torchmetrics.StructuralSimilarityIndexMeasure(data_range=data_range)
	else:
		# FIX: Use channel_axis=2 for modern scikit-image versions to handle HWC format correctly.
		# Fallback to multichannel=True for older versions.
		try:
			return ssim(image1, image2, data_range=data_range, channel_axis=2, win_size=7)
		except TypeError:
			return ssim(image1, image2, data_range=data_range, multichannel=True, win_size=7)

PSNR = SSIM = L1 = L2 = 0.0
metrics_count = 0

# Use the mapping function instead of simple sorting
paired_files = map_files(args.images_path1, args.images_path2)

if not paired_files:
    print("Error: No valid pairs found.")
    exit()

print(f"Evaluating {len(paired_files)} pairs...")
print(f"{'Filename':<30} | {'SSIM':<10}")
print("-" * 45)

# for gt_path, pred_path in tqdm(paired_files):
for gt_path, pred_path in paired_files:
	img1 = cv2.imread(gt_path)
	img2 = cv2.imread(pred_path)
	
	# --- FIX 1: Safety Check for failed image loads ---
	if img1 is None or img2 is None:
		print(f"\nWarning: Skipping pair due to load failure. GT: {gt_path}, Predicted: {pred_path}")
		continue

	# Check if sizes match, if not, resize the prediction to match GT dimensions
	if img1.shape != img2.shape:
		img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))


	img1 = img1 / 255.0 # Normalize to [0, 1]
	img2 = img2 / 255.0 # Normalize to [0, 1]
	
	# --- FIX 3: Ensure images are at least 7x7 before processing ---
	# This should always be true for 640x640 images, but is a final guardrail.
	if img1.shape[0] < 7 or img1.shape[1] < 7:
		print(f"\nWarning: Skipping {gt_path} as image dimensions are too small for SSIM (min 7x7).")
		continue
    
	current_ssim = 0.0
	if args.metric == "PSNR" or args.metric == "all":
		MSE = L2_distance(img1, img2)
		PSNR += calculate_PSNR(MSE, MAX_pixel=1)
	if args.metric == "L1" or args.metric == "all":
		L1 += L1_distance(img1, img2)
	if args.metric == "L2" or args.metric == "all":
		L2 += L2_distance(img1, img2)
	if args.metric == "SSIM" or args.metric == "all":
		current_ssim = calculate_SSIM(img1, img2, data_range=1, multichannel=True)
		SSIM += current_ssim
		# Print individual SSIM
		print(f"{os.path.basename(pred_path):<30} | {current_ssim:.4f}")
	
	metrics_count += 1

print("-" * 45)
if metrics_count > 0:
	if args.metric == "PSNR" or args.metric == "all":
		PSNR = PSNR / metrics_count
		print("Average PSNR: {:.4f}" .format(PSNR))
	if args.metric == "L1" or args.metric == "all":
		L1 = L1 / metrics_count
		print("Average L1: {:.4f}" .format(L1))
	if args.metric == "L2" or args.metric == "all":
		L2 = L2 / metrics_count
		print("Average L2: {:.4f}" .format(L2))
	if args.metric == "SSIM" or args.metric == "all":
		SSIM = SSIM / metrics_count
		print("Average SSIM: {:.4f}" .format(SSIM))
else:
	print("No metrics calculated.")
print("DONE!")