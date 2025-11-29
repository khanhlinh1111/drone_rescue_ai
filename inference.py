import torch
import time
import cv2
import numpy as np
from models.detector import SiamCenterNet

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
MODEL_PATH = "checkpoints/best_model.pth"

def load_model():
    model = SiamCenterNet(pretrained=False)
    try:
        model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
        print("Loaded trained weights.")
    except:
        print("Warning: No weights found, using random init for benchmark.")
    
    model.to(DEVICE)
    model.eval()
    return model

def benchmark_latency(model, input_size=512):
    print("\n>>> Starting Benchmark on", DEVICE)
    q = torch.randn(1, 3, input_size, input_size).to(DEVICE)
    refs = torch.randn(1, 3, 3, input_size, input_size).to(DEVICE)
    
    for _ in range(10):
        _ = model(q, refs)
        
    start_time = time.time()
    iterations = 100
    with torch.no_grad():
        for _ in range(iterations):
            _ = model(q, refs)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                
    avg_time = (time.time() - start_time) / iterations * 1000
    print(f"Average Latency (FP32): {avg_time:.2f} ms")
    print(f"Estimated FPS: {1000/avg_time:.2f}")
    
    if avg_time > 30:
        print("WARN: Latency > 30ms. Consider optimizing (TensorRT/FP16).")
    else:
        print("PASS: Real-time capability confirmed.")

if __name__ == "__main__":
    model = load_model()
    benchmark_latency(model)
