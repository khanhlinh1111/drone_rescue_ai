import torch
from torch.utils.data import DataLoader
import torch.optim as optim
from models.detector import SiamCenterNet
from models.loss import SiamLoss
from utils.dataset import DroneDataset
from tqdm import tqdm
import os

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
BATCH_SIZE = 2
LR = 1e-4
EPOCHS = 3
IMG_SIZE = 512
SAVE_DIR = "./checkpoints"
DATA_DIR = "./processed_data"

def train():
    os.makedirs(SAVE_DIR, exist_ok=True)
    
    print(f">>> Initializing Model on {DEVICE}...")
    model = SiamCenterNet(pretrained=True).to(DEVICE)
    criterion = SiamLoss().to(DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3, verbose=True)

    print(">>> Loading Datasets...")
    try:
        train_dataset = DroneDataset(f"{DATA_DIR}/train_data.json", img_size=IMG_SIZE, is_train=True)
        val_dataset = DroneDataset(f"{DATA_DIR}/val_data.json", img_size=IMG_SIZE, is_train=False)
        
        train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
        val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)
    except FileNotFoundError:
        print("ERROR: Dataset JSON not found. Run 'prepare_data.py' first!")
        return

    best_val_loss = float('inf')
    
    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Train]")
        
        for q_imgs, ref_imgs, targets in pbar:
            q_imgs, ref_imgs = q_imgs.to(DEVICE), ref_imgs.to(DEVICE)
            hm_gt, wh_gt, offset_gt, mask = [t.to(DEVICE) for t in targets]
            
            outputs = model(q_imgs, ref_imgs)
            loss, loss_stats = criterion(outputs, (hm_gt, wh_gt, offset_gt, mask))
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            pbar.set_postfix(loss=loss.item(), hm=loss_stats['hm_loss'].item())
        
        avg_train_loss = train_loss / len(train_loader)
        
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for q_imgs, ref_imgs, targets in tqdm(val_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Val]", leave=False):
                q_imgs, ref_imgs = q_imgs.to(DEVICE), ref_imgs.to(DEVICE)
                hm_gt, wh_gt, offset_gt, mask = [t.to(DEVICE) for t in targets]
                
                outputs = model(q_imgs, ref_imgs)
                loss, _ = criterion(outputs, (hm_gt, wh_gt, offset_gt, mask))
                val_loss += loss.item()
        
        avg_val_loss = val_loss / len(val_loader)
        
        print(f"Epoch {epoch+1}: Train Loss = {avg_train_loss:.4f}, Val Loss = {avg_val_loss:.4f}")
        scheduler.step(avg_val_loss)
        
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), f"{SAVE_DIR}/best_model.pth")
            print(">>> Saved New Best Model!")
            
    print(">>> Training Completed.")

if __name__ == "__main__":
    train()
