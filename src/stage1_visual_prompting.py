import os
import cv2
import numpy as np
from pathlib import Path
import argparse
from decord import VideoReader, cpu
from tqdm import tqdm
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def extract_keyframes(video_path: Path, num_frames: int = 3) -> tuple[list[np.ndarray], list[int]]:
    """Extracts evenly spaced keyframes from a video."""
    vr = VideoReader(str(video_path), ctx=cpu(0))
    total_frames = len(vr)
    
    # Avoid the very first and very last frames which might be black/faded
    # e.g., for 3 frames: 15%, 50%, 85%
    if num_frames == 1:
        indices = [total_frames // 2]
    else:
        start_idx = int(total_frames * 0.15)
        end_idx = int(total_frames * 0.85)
        indices = np.linspace(start_idx, end_idx, num_frames, dtype=int).tolist()
        
    frames = vr.get_batch(indices).asnumpy()
    return frames, indices

def apply_bounding_box(image: np.ndarray, mask: np.ndarray, padding: int = 10) -> np.ndarray:
    """Draws a bright green bounding box around the masked region with padding."""
    # image is RGB, mask is grayscale (H, W)
    overlay = image.copy()
    
    # Resize mask if dimensions don't match
    if mask.shape[:2] != image.shape[:2]:
        mask = cv2.resize(mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
        
    # Ensure mask is boolean
    bool_mask = mask > 127
    
    # Find bounding box
    y_indices, x_indices = np.where(bool_mask)
    if len(y_indices) > 0 and len(x_indices) > 0:
        y_min, y_max = y_indices.min(), y_indices.max()
        x_min, x_max = x_indices.min(), x_indices.max()
        
        # Add padding
        h, w = image.shape[:2]
        y_min = max(0, y_min - padding)
        y_max = min(h - 1, y_max + padding)
        x_min = max(0, x_min - padding)
        x_max = min(w - 1, x_max + padding)
        
        # Draw a thick green bounding box (RGB: 0, 255, 0)
        cv2.rectangle(overlay, (x_min, y_min), (x_max, y_max), (0, 255, 0), 4)
        
    return overlay

def process_video_folder(folder_path: Path, num_frames: int = 3):
    """Processes a single video folder, extracting keyframes and applying masks."""
    source_video = folder_path / "source.mp4"
    masks_dir = folder_path / "masks"
    output_dir = folder_path / "keyframes"
    
    if not source_video.exists():
        logging.warning(f"Source video not found in {folder_path}. Skipping.")
        return
        
    if not masks_dir.exists():
        logging.warning(f"Masks directory not found in {folder_path}. Skipping.")
        return
        
    output_dir.mkdir(exist_ok=True)
    
    # 1. Extract keyframes from source video
    try:
        source_frames, frame_indices = extract_keyframes(source_video, num_frames)
    except Exception as e:
        logging.error(f"Failed to read {source_video}: {e}")
        return
        
    # Save original keyframes
    orig_dir = output_dir / "original"
    orig_dir.mkdir(exist_ok=True)
    for i, frame in enumerate(source_frames):
        # decord is RGB, cv2 saves in BGR
        cv2.imwrite(str(orig_dir / f"frame_{i}.jpg"), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        
    # 2. Process each mask
    mask_files = list(masks_dir.glob("*.mp4"))
    
    # To compute background, we need to accumulate the union of all masks for each keyframe
    # Shape: (num_frames, H, W)
    union_masks = [np.zeros(source_frames[0].shape[:2], dtype=bool) for _ in range(num_frames)]
    
    for mask_file in mask_files:
        mask_name = mask_file.stem
        mask_out_dir = output_dir / mask_name
        mask_out_dir.mkdir(exist_ok=True)
        
        try:
            vr_mask = VideoReader(str(mask_file), ctx=cpu(0))
            mask_total_frames = len(vr_mask)
            safe_indices = [min(idx, mask_total_frames - 1) for idx in frame_indices]
            mask_frames = vr_mask.get_batch(safe_indices).asnumpy()
        except Exception as e:
            logging.error(f"Failed to read mask {mask_file}: {e}")
            continue
            
        for i, (img, mask_img) in enumerate(zip(source_frames, mask_frames)):
            # mask_img might be RGB or grayscale. Convert to grayscale if needed.
            if mask_img.ndim == 3:
                mask_gray = cv2.cvtColor(mask_img, cv2.COLOR_RGB2GRAY)
            else:
                mask_gray = mask_img
                
            # Resize mask if dimensions don't match
            if mask_gray.shape[:2] != img.shape[:2]:
                mask_gray = cv2.resize(mask_gray, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
                
            # Apply bounding box
            highlighted = apply_bounding_box(img, mask_gray)
            cv2.imwrite(str(mask_out_dir / f"frame_{i}.jpg"), cv2.cvtColor(highlighted, cv2.COLOR_RGB2BGR))
            
            # Update union mask
            union_masks[i] = np.logical_or(union_masks[i], mask_gray > 127)
            
    # 3. Process background (inverse of union mask)
    # For background, we don't draw a bounding box, we just save the original frames
    # The VLM will be prompted to describe the background based on the original frames
    bg_out_dir = output_dir / "background"
    bg_out_dir.mkdir(exist_ok=True)
    
    for i, img in enumerate(source_frames):
        cv2.imwrite(str(bg_out_dir / f"frame_{i}.jpg"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

def main():
    parser = argparse.ArgumentParser(description="Extract keyframes and apply visual prompts (red highlights) to masks.")
    parser.add_argument("--data_dir", type=str, default="data/OurBench", help="Path to the dataset directory")
    parser.add_argument("--num_frames", type=int, default=3, help="Number of keyframes to extract per video")
    args = parser.parse_args()
    
    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        logging.error(f"Data directory {data_dir} does not exist.")
        return
        
    video_folders = [d for d in data_dir.iterdir() if d.is_dir()]
    logging.info(f"Found {len(video_folders)} video folders to process.")
    
    for folder in tqdm(video_folders, desc="Processing videos"):
        process_video_folder(folder, args.num_frames)
        
    logging.info("Stage 1: Visual Prompting completed successfully.")

if __name__ == "__main__":
    main()
