import json
import cv2
import os
import numpy as np
from pathlib import Path
from tqdm import tqdm
import shutil
import random

RAW_DATA_DIR = "./dataset"
OUTPUT_DIR = "./processed_data"
TRAIN_RATIO = 0.8 

def process_video(video_dir, output_img_dir, annotations, video_id):
    video_path = list(video_dir.glob("*.mp4"))[0]
    ref_imgs_dir = video_dir / "object_images"
    ref_paths = sorted([str(p.absolute()) for p in ref_imgs_dir.glob("*.jpg")])
    
    cap = cv2.VideoCapture(str(video_path))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    frame_bbox_map = {}
    for interval in annotations:
        for bbox_data in interval['bboxes']:
            fid = bbox_data['frame']
            box = [bbox_data['x1'], bbox_data['y1'], bbox_data['x2'], bbox_data['y2']]
            frame_bbox_map[fid] = box

    processed_samples = []
    
    for fid, box in tqdm(frame_bbox_map.items(), desc=f"Processing {video_id}", leave=False):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fid)
        ret, frame = cap.read()
        if not ret:
            continue
            
        frame_filename = f"{video_id}_frame_{fid:06d}.jpg"
        save_path = os.path.join(output_img_dir, frame_filename)
        cv2.imwrite(save_path, frame)
        
        x1, y1, x2, y2 = box
        cx = ((x1 + x2) / 2) / width
        cy = ((y1 + y2) / 2) / height
        w = (x2 - x1) / width
        h = (y2 - y1) / height
        
        processed_samples.append({
            'query_path': os.path.abspath(save_path),
            'ref_paths': ref_paths,
            'bbox': [cx, cy, w, h],
            'video_id': video_id,
            'orig_size': [width, height]
        })
        
    cap.release()
    return processed_samples

def main():
    data_root = Path(RAW_DATA_DIR)
    samples_dir = data_root / "samples"
    annot_file = data_root / "annotations" / "annotations.json"
    
    out_root = Path(OUTPUT_DIR)
    out_imgs = out_root / "images"
    out_imgs.mkdir(parents=True, exist_ok=True)
    
    if not annot_file.exists():
        print(f"ERROR: {annot_file} not found. Please check dataset structure.")
        return

    print(f">>> Loading annotations from {annot_file}")
    with open(annot_file, 'r') as f:
        raw_annots = json.load(f)
    
    all_samples = []
    
    for vid_data in tqdm(raw_annots, desc="Total Videos"):
        video_id_json = vid_data['video_id']
        found_dir = None
        
        if (samples_dir / video_id_json).exists():
            found_dir = samples_dir / video_id_json
        else:
            vid_num = ''.join(filter(str.isdigit, video_id_json))
            for d in samples_dir.iterdir():
                if d.is_dir():
                    try:
                        if int(vid_num) == int(''.join(filter(str.isdigit, d.name))):
                            found_dir = d
                            break
                    except: pass
        
        if found_dir is None:
            print(f"[WARN] Folder for {video_id_json} not found. Skipping.")
            continue
            
        samples = process_video(found_dir, out_imgs, vid_data['annotations'], video_id_json)
        all_samples.extend(samples)

    unique_videos = list(set([s['video_id'] for s in all_samples]))
    random.shuffle(unique_videos)
    
    split_idx = int(len(unique_videos) * TRAIN_RATIO)
    train_vids = unique_videos[:split_idx]
    val_vids = unique_videos[split_idx:]
    
    train_data = [s for s in all_samples if s['video_id'] in train_vids]
    val_data = [s for s in all_samples if s['video_id'] in val_vids]
    
    print(f">>> Saving splits to {OUTPUT_DIR}")
    with open(out_root / "train_data.json", 'w') as f:
        json.dump(train_data, f)
    with open(out_root / "val_data.json", 'w') as f:
        json.dump(val_data, f)
        
    print(f"Done! Train samples: {len(train_data)}, Val samples: {len(val_data)}")

if __name__ == "__main__":
    main()
