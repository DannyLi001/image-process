import cv2
import os
import glob
import numpy as np

# --- CONFIGURATION ---
# BASE_DIR = "/home/justin/Work/UCSD/ECE253/MSEC_dataset"
BASE_DIR = "/home/justin/Work/UCSD/ECE253/dataset"

# Source: Path where the square GAN outputs are currently saved (e.g., 256x256)
INPUT_GAN_DIR = os.path.join(BASE_DIR, "ECM_output", "exposure_correction_experiment", "test_100", "images")

# Destination: A new folder to save the resized, rectangular images
OUTPUT_RECT_DIR = os.path.join(BASE_DIR, "ECM_output_resized")

# Target dimensions (Height, Width)
TARGET_HEIGHT = 850
TARGET_WIDTH = 1277
# ---------------------

def resize_images(input_dir, output_dir, target_w, target_h):
    """
    Resizes all images in input_dir to the specified width and height
    using OpenCV's standard interpolation.
    """
    os.makedirs(output_dir, exist_ok=True)
    print(f"Starting resize process. Target size: {target_w}x{target_h}")
    print(f"Reading from: {input_dir}")
    print(f"Saving to: {output_dir}")

    # Search for common image file types
    search_pattern = os.path.join(input_dir, "*.*")
    image_files = [f for f in glob.glob(search_pattern) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    
    if not image_files:
        print("Error: No images found in the input directory. Check your INPUT_GAN_DIR path.")
        return

    count = 0
    for file_path in image_files:
        filename = os.path.basename(file_path)
        
        # Skip original/real inputs saved by the model
        # if "real" in filename or "input" in filename.lower():
        #     continue
            
        img = cv2.imread(file_path)
        
        if img is None:
            print(f"Warning: Could not read image {filename}. Skipping.")
            continue
        
        # Perform resize using bilinear interpolation (INTER_LINEAR is good quality)
        resized_img = cv2.resize(
            img, 
            (target_w, target_h), 
            interpolation=cv2.INTER_LINEAR
        )
        
        # Create output filename and path
        output_path = os.path.join(output_dir, filename)
        cv2.imwrite(output_path, resized_img)
        count += 1
        
        if count % 20 == 0:
            print(f"Processed {count} images...")

    print("-" * 50)
    print(f"SUCCESS: Resized and saved {count} images to {output_dir}")


if __name__ == "__main__":
    resize_images(INPUT_GAN_DIR, OUTPUT_RECT_DIR, TARGET_WIDTH, TARGET_HEIGHT)