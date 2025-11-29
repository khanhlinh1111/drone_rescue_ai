import torch
import time
import cv2
import numpy as np
import argparse
import os
from models.detector import SiamCenterNet

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
MODEL_PATH = "checkpoints/best_model.pth"
IMG_SIZE = 512

def load_model():
    model = SiamCenterNet(pretrained=False)
    if os.path.exists(MODEL_PATH):
        model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
        print(f">>> Loaded weights from {MODEL_PATH}")
    else:
        print(">>> WARNING: No weights found at checkpoint path. Using random init (predictions will be garbage).")
    
    model.to(DEVICE)
    model.eval()
    return model

def preprocess(img_path):
    img = cv2.imread(img_path)
    if img is None:
        raise ValueError(f"Could not read image: {img_path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Resize and Normalize (Mean/Std from ImageNet or custom)
    img_resized = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img_norm = img_resized.astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    img_norm = (img_norm - mean) / std
    
    # CHW format
    img_t = torch.from_numpy(img_norm).permute(2, 0, 1).unsqueeze(0).float()
    return img, img_t

def postprocess(hm, wh, offset, threshold=0.3):
    hm = torch.sigmoid(hm)
    hm = hm.squeeze(0).squeeze(0).cpu().numpy()
    wh = wh.squeeze(0).cpu().numpy()
    offset = offset.squeeze(0).cpu().numpy()
    
    # Find peaks
    peaks = np.argwhere(hm > threshold)
    
    detections = []
    down_ratio = IMG_SIZE / hm.shape[0] # Should be 4 or similar based on backbone stride
    
    for y, x in peaks:
        score = hm[y, x]
        
        w_pred = wh[0, y, x] * IMG_SIZE
        h_pred = wh[1, y, x] * IMG_SIZE
        
        off_x = offset[0, y, x]
        off_y = offset[1, y, x]
        
        ct_x = (x + off_x) * down_ratio
        ct_y = (y + off_y) * down_ratio
        
        x1 = int(ct_x - w_pred / 2)
        y1 = int(ct_y - h_pred / 2)
        x2 = int(ct_x + w_pred / 2)
        y2 = int(ct_y + h_pred / 2)
        
        detections.append([x1, y1, x2, y2, score])
        
    return detections

def run_demo(model, query_path, ref_path):
    print(f">>> Running Inference...")
    print(f"Query: {query_path}")
    print(f"Ref: {ref_path}")
    
    # Prepare Query
    orig_q, q_t = preprocess(query_path)
    
    # Prepare Reference (Single shot for demo, duplicated to 3 for model input)
    _, r_t = preprocess(ref_path)
    refs_t = torch.stack([r_t.squeeze(0)] * 3).unsqueeze(0) # [1, 3, 3, H, W]
    
    q_t = q_t.to(DEVICE)
    refs_t = refs_t.to(DEVICE)
    
    with torch.no_grad():
        hm, wh, offset = model(q_t, refs_t)
        
    detections = postprocess(hm, wh, offset)
    
    # Visualize
    out_img = cv2.resize(orig_q, (IMG_SIZE, IMG_SIZE))
    out_img = cv2.cvtColor(out_img, cv2.COLOR_RGB2BGR)
    
    if not detections:
        print("No detections found.")
    
    for x1, y1, x2, y2, score in detections:
        print(f"Found object at [{x1}, {y1}, {x2}, {y2}] with score {score:.2f}")
        cv2.rectangle(out_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(out_img, f"{score:.2f}", (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
    cv2.imwrite("result.jpg", out_img)
    print(">>> Result saved to 'result.jpg'")

def benchmark_latency(model):
    print("\n>>> Starting Benchmark on", DEVICE)
    q = torch.randn(1, 3, IMG_SIZE, IMG_SIZE).to(DEVICE)
    refs = torch.randn(1, 3, 3, IMG_SIZE, IMG_SIZE).to(DEVICE)
    
    # Warmup
    for _ in range(10): _ = model(q, refs)
        
    start_time = time.time()
    iterations = 100
    with torch.no_grad():
        for _ in range(iterations):
            _ = model(q, refs)
            if torch.cuda.is_available(): torch.cuda.synchronize()
                
    avg_time = (time.time() - start_time) / iterations * 1000
    print(f"Average Latency (FP32): {avg_time:.2f} ms")
    print(f"Estimated FPS: {1000/avg_time:.2f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', type=str, default='benchmark', choices=['benchmark', 'demo'])
    parser.add_argument('--query', type=str, help='Path to query image')
    parser.add_argument('--ref', type=str, help='Path to reference image')
    args = parser.parse_args()
    
    model = load_model()
    
    if args.mode == 'benchmark':
        benchmark_latency(model)
    elif args.mode == 'demo':
        if not args.query or not args.ref:
            print("Error: --query and --ref are required for demo mode.")
        else:
            run_demo(model, args.query, args.ref)