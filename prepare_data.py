import json
import cv2
import os
import numpy as np
from pathlib import Path
from tqdm import tqdm
import random
import argparse

# Default paths
RAW_DATA_DIR = "./dataset"
OUTPUT_DIR = "./processed_data"
TRAIN_RATIO = 0.8

def parse_args():
    parser = argparse.ArgumentParser(description="Prepare Zalo AI Challenge Dataset")
    parser.add_argument('--input', type=str, default=RAW_DATA_DIR, help="Path to dataset root (containing samples/ and annotations/)")
    parser.add_argument('--output', type=str, default=OUTPUT_DIR, help="Path to save processed JSONs and extracted images")
    return parser.parse_args()

def process_video(video_dir, output_img_dir, annotations, video_id):
    # Find video file
    video_files = list(video_dir.glob("*.mp4"))
    if not video_files:
        print(f"[WARN] No .mp4 found in {video_dir}. Skipping.")
        return []
    video_path = video_files[0]

    # Find reference images
    ref_imgs_dir = video_dir / "object_images"
    ref_paths = sorted([str(p.absolute()) for p in ref_imgs_dir.glob("*.jpg")])
    if len(ref_paths) < 1:
         print(f"[WARN] No reference images found in {ref_imgs_dir}. Skipping.")
         return []

    # Open Video
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"[ERR] Could not open video {video_path}")
        return []

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Map frame_id -> [x1, y1, x2, y2]
    frame_bbox_map = {}
    for interval in annotations:
        if 'bboxes' in interval:
            for bbox_data in interval['bboxes']:
                fid = bbox_data['frame']
                # Validate coordinates
                x1, y1, x2, y2 = bbox_data['x1'], bbox_data['y1'], bbox_data['x2'], bbox_data['y2']
                if x2 <= x1 or y2 <= y1: continue
                frame_bbox_map[fid] = [x1, y1, x2, y2]

    processed_samples = []
    
    # Iterate only through annotated frames to save time
    # Sorting frames to optimize seek
    sorted_frames = sorted(frame_bbox_map.keys())
    
    for fid in sorted_frames:
        box = frame_bbox_map[fid]
        
        # Set frame position
        cap.set(cv2.CAP_PROP_POS_FRAMES, fid)
        ret, frame = cap.read()
        if not ret:
            continue
            
        # Save Query Image (Frame)
        frame_filename = f"{video_id}_frame_{fid:06d}.jpg"
        save_path = os.path.join(output_img_dir, frame_filename)
        
        # Only write if not exists (resume capability)
        if not os.path.exists(save_path):
            cv2.imwrite(save_path, frame)
        
        # Normalize BBox (YOLO format: center_x, center_y, w, h)
        x1, y1, x2, y2 = box
        cx = ((x1 + x2) / 2) / width
        cy = ((y1 + y2) / 2) / height
        w = (x2 - x1) / width
        h = (y2 - y1) / height
        
        processed_samples.append({
            'query_path': os.path.abspath(save_path),
            'ref_paths': ref_paths,
            'bbox': [cx, cy, w, h], # Normalized 0-1
            'video_id': video_id,
            'frame_id': fid,
            'orig_size': [width, height]
        })
        
    cap.release()
    return processed_samples

def main():
    args = parse_args()
    
    data_root = Path(args.input)
    samples_dir = data_root / "samples"
    annot_file = data_root / "annotations" / "annotations.json"
    
    out_root = Path(args.output)
    out_imgs = out_root / "images"
    out_imgs.mkdir(parents=True, exist_ok=True)
    
    if not annot_file.exists():
        print(f"ERROR: Annotation file not found at {annot_file}")
        print("Please ensure structure: dataset/annotations/annotations.json")
        return

    print(f">>> Loading annotations...")
    with open(annot_file, 'r') as f:
        raw_annots = json.load(f)
    
    all_samples = []
    
    print(f">>> Processing {len(raw_annots)} videos...")
    
    for vid_record in tqdm(raw_annots):
        # Handle mismatch: JSON "drone_video_01" vs Folder "drone_video_001"
        # Strategy: Normalize both to digits and match
        video_id_key = vid_record['video_id']
        
        # Try direct match first
        target_dir = samples_dir / video_id_key
        
        if not target_dir.exists():
            # Fallback: fuzzy match by numeric suffix
            vid_num_str = ''.join(filter(str.isdigit, video_id_key))
            if not vid_num_str: continue
            vid_num = int(vid_num_str)
            
            found = False
            for candidate in samples_dir.iterdir():
                if candidate.is_dir() and "drone_video" in candidate.name:
                    cand_num_str = ''.join(filter(str.isdigit, candidate.name))
                    if cand_num_str and int(cand_num_str) == vid_num:
                        target_dir = candidate
                        found = True
                        break
            if not found:
                print(f"[WARN] Could not locate folder for ID {video_id_key}")
                continue
        
        samples = process_video(target_dir, out_imgs, vid_record['annotations'], video_id_key)
        all_samples.extend(samples)

    # Split by Video ID to prevent data leakage (frames from same video in both train and val)
    unique_videos = list(set([s['video_id'] for s in all_samples]))
    random.shuffle(unique_videos)
    
    split_idx = int(len(unique_videos) * TRAIN_RATIO)
    train_vids = unique_videos[:split_idx]
    val_vids = unique_videos[split_idx:]
    
    train_data = [s for s in all_samples if s['video_id'] in train_vids]
    val_data = [s for s in all_samples if s['video_id'] in val_vids]
    
    print(f">>> Processed Data Stats:")
    print(f"    Total Frames: {len(all_samples)}")
    print(f"    Training Frames: {len(train_data)} (from {len(train_vids)} videos)")
    print(f"    Validation Frames: {len(val_data)} (from {len(val_vids)} videos)")
    
    with open(out_root / "train_data.json", 'w') as f:
        json.dump(train_data, f, indent=2)
    
    with open(out_root / "val_data.json", 'w') as f:
        json.dump(val_data, f, indent=2)
        
    print(f">>> Saved metadata to {out_root}")

if __name__ == "__main__":
    main()