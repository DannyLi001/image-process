import cv2
import numpy as np
import os
import glob
from skimage.metrics import structural_similarity as ssim

# --- CONFIGURATION (UPDATE THESE PATHS) ---
# BASE_DIR = "/home/justin/Work/UCSD/ECE253/MSEC_dataset"
BASE_DIR = "/home/justin/Work/UCSD/ECE253/dataset"
GT_DIR = os.path.join(BASE_DIR, "ground_truth")
INPUT_DIR = os.path.join(BASE_DIR, "input")
OUTPUT_DIR = os.path.join(BASE_DIR, "CLAHE_output")
# --------------------------------------------

def CLAHE(image, clip_limit, tile_size):
    """
    Applies CLAHE to the Luminance (Y) channel of an image (YCrCb color space).
    [cite_start]Ref: Proposal Section 3.1.1 [cite: 95]
    """
    if image is None:
        return None
        
    # 1. Convert BGR to YCrCb color space
    y_crcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
    
    # 2. Split channels: Y (Luminance), Cr, Cb
    y, cr, cb = cv2.split(y_crcb)
    
    # 3. Create CLAHE object and apply to Y channel
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_size, tile_size))
    y_eq = clahe.apply(y)
    
    # 4. Merge channels back and convert back to BGR
    y_crcb_eq = cv2.merge((y_eq, cr, cb))
    result = cv2.cvtColor(y_crcb_eq, cv2.COLOR_YCrCb2BGR)
    
    return result

def run_unified_grid_search_4_inputs(gt_dir, input_dir):
    """
    Performs the grid search.
    For every GT image (imgN_gt), it processes 4 inputs (imgN_1, imgN_2, imgN_3, imgN_4).
    """

    clip_limits = [1.0, 2.0, 3.0, 4.0] 
    tile_sizes = [1, 2, 4, 8]
    
    best_score = -1
    best_params = {}
    
    # 1. Determine the total number of image sets based on GT folder
    gt_files = glob.glob(os.path.join(gt_dir, "*_gt.jpg"))
    gt_count = len(gt_files)
    
    if gt_count == 0:
        print(f"Error: No Ground Truth files found in {gt_dir}.")
        return

    print(f"\n--- Starting Unified CLAHE Grid Search ---")
    print(f"Dataset: {gt_count} Scenes. Each scene has 1 GT and 4 Inputs.")
    print(f"{'Clip Limit':<12} {'Tile Size':<10} {'Mean SSIM':<10}")
    print("-" * 35)

    # 2. Grid Search Loops
    for cl in clip_limits:
        for ts in tile_sizes:
            all_ssim_scores = []
            
            # Iterate through all scenes (Set 1 to Set N)
            for i in range(1, gt_count + 1):
                
                # Load Ground Truth
                gt_filename = f"img{i}_gt.jpg"
                gt_path = os.path.join(gt_dir, gt_filename)
                img_gt = cv2.imread(gt_path)
                
                if img_gt is None:
                    continue

                # Iterate through the 4 corresponding inputs for this scene
                # imgN_1, imgN_2, imgN_3, imgN_4
                for j in range(1, 5): 
                    input_filename = f"img{i}_{j}.jpg"
                    input_path = os.path.join(input_dir, input_filename)
                    
                    img_input = cv2.imread(input_path)
                    
                    if img_input is None:
                        continue
                        
                    # Apply Correction
                    img_corrected = CLAHE(img_input, cl, ts)
                    
                    # Calculate SSIM
                    score = ssim(img_gt, img_corrected, channel_axis=2, win_size=7)
                    all_ssim_scores.append(score)
            
            # Calculate the Mean SSIM across the entire dataset
            avg_ssim = np.mean(all_ssim_scores) if all_ssim_scores else 0.0
            
            print(f"{cl:<12} {ts:<10} {avg_ssim:.4f}")
            
            # Track best result
            if avg_ssim > best_score:
                best_score = avg_ssim
                best_params = {'clip_limit': cl, 'tile_size': ts}

    print("\n--- Best Unified Configuration ---")
    print(f"Clip Limit: {best_params['clip_limit']}")
    print(f"Tile Size: {best_params['tile_size']}x{best_params['tile_size']}")
    print(f"Highest Mean SSIM: {best_score:.4f}")
    
    print("\n(Use these parameters for the 'Proposed Work' evaluation in your report)")
    return best_params


def Correction(params):
    # 1. Create Output Directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"\n--- Generating and Saving Corrected Images ---")
    print(f"Output Folder: {OUTPUT_DIR}")
    
    CLIP_LIMIT = params['clip_limit']
    TILE_SIZE = params['tile_size']
    
    print(f"Using Params: Clip Limit={CLIP_LIMIT}, Tile Size={TILE_SIZE}x{TILE_SIZE}")
    print(f"{'Saved Filename':<25} | {'SSIM Score'}")
    print("-" * 45)

    # 2. Get all input images (Sorted for easier reading)
    input_files = sorted(glob.glob(os.path.join(INPUT_DIR, "*.JPG")))
    
    if not input_files:
        print("No images found in input folder.")
        return

    count = 0
    SSIM = 0
    for file_path in input_files:
        filename = os.path.basename(file_path)
        img = cv2.imread(file_path)
        
        if img is None:
            print(f"Could not read: {filename}")
            continue
            
        # Apply Correction
        corrected_img = CLAHE(img, CLIP_LIMIT, TILE_SIZE)
        
        # Save Result
        name_no_ext, ext = os.path.splitext(filename)
        output_filename = f"{name_no_ext}_clahe{ext}"
        output_path = os.path.join(OUTPUT_DIR, output_filename)
        cv2.imwrite(output_path, corrected_img)
        
        # --- Calculate Individual SSIM for the saved image ---
        # 1. Parse the Scene ID from the filename "img{ID}_{variant}.jpg"
        try:
            scene_part = name_no_ext.split('_')[0] 
            scene_id = scene_part.replace('img', '') 
            
            # 2. Load corresponding Ground Truth
            gt_filename = f"img{scene_id}_gt.jpg"
            gt_path = os.path.join(GT_DIR, gt_filename)
            img_gt = cv2.imread(gt_path)

            # 3. Calculate and Print SSIM
            if img_gt is not None:
                score = ssim(img_gt, corrected_img, channel_axis=2, win_size=7)
                SSIM += score
                print(f"{output_filename:<25} | {score:.4f}")
            else:
                print(f"{output_filename:<25} | GT Not Found")
                
        except Exception as e:
            print(f"{output_filename:<25} | Error parsing ID")

        count += 1

    print("-" * 45)
    SSIM = SSIM / count
    print("Average SSIM: {:.4f}" .format(SSIM))
    print(f"\n--- Success! Saved {count} predicted images to '{OUTPUT_DIR}' ---")

if __name__ == "__main__":
    # params = run_unified_grid_search_4_inputs(GT_DIR, INPUT_DIR)

    params = {}
    params['clip_limit'] = 4.0
    params['tile_size'] = 1
    Correction(params)
