import torch
import numpy as np
import os
import random
from model import UNet3D
from dataset import BraTSPatchDataset
from torch.utils.data import DataLoader

print("Initiating Official Mathematical Evaluation...")

# ==========================================
# CONFIGURATION PATHS
# Update these to match your local directory structure
# ==========================================
WEIGHTS_PATH = './brats_latest_4ch.pth'
DATASET_ROOT = './BraTS2020_TrainingData/MICCAI_BraTS2020_TrainingData'

def calculate_dice(pred_mask, true_mask):
    """Calculates the physical overlap between two 3D shapes."""
    smooth = 1e-6 
    pred_binary = (pred_mask > 0).astype(float)
    true_binary = (true_mask > 0).astype(float)
    
    intersection = np.sum(pred_binary * true_binary)
    volume_sum = np.sum(pred_binary) + np.sum(true_binary)
    
    return (2.0 * intersection + smooth) / (volume_sum + smooth)

if __name__ == '__main__':
    # 1. LOAD THE 100-EPOCH BRAIN
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = UNet3D(in_channels=4, out_channels=4).to(device)

    if not os.path.exists(WEIGHTS_PATH):
        raise FileNotFoundError(f"❌ ERROR: Could not find weights at {WEIGHTS_PATH}. Please ensure the .pth file is in the root directory.")

    if not os.path.exists(DATASET_ROOT):
        raise FileNotFoundError(f"❌ ERROR: Could not find dataset at {DATASET_ROOT}. Please update the DATASET_ROOT variable.")

    checkpoint = torch.load(WEIGHTS_PATH, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    print("✅ Epoch 100 Brain Locked and Loaded.")

    # 2. FIND DATA
    all_patients = [os.path.join(DATASET_ROOT, f) for f in os.listdir(DATASET_ROOT) if f.startswith('BraTS20_Training')]
    clean_patients = [p for p in all_patients if os.path.exists(os.path.join(p, f"{os.path.basename(p)}_seg.nii")) or os.path.exists(os.path.join(p, f"{os.path.basename(p)}_seg.nii.gz"))]

    test_subjects = random.sample(clean_patients, min(20, len(clean_patients)))
    print(f"📊 Running evaluation on {len(test_subjects)} random patients...\n")

    # 3. USE THE OFFICIAL DATALOADER
    dataset = BraTSPatchDataset(test_subjects, patch_size=(64, 64, 64), patches_per_patient=3)
    loader = DataLoader(dataset, batch_size=1, shuffle=False)

    total_dice = 0.0
    valid_patches = 0

    for i, (images, masks) in enumerate(loader):
        images = images.to(device)
        
        # Squeeze the extra channel dimension out of the ground truth if it exists
        if len(masks.shape) == 5:
            masks = masks.squeeze(1)
            
        actual_mask_np = masks[0].cpu().numpy()
        
        # Skip empty patches (Evaluating an empty patch mathematically skews the score)
        if np.sum(actual_mask_np > 0) < 50:
            continue
            
        with torch.no_grad():
            output = model(images)
            predicted_mask = torch.argmax(output, dim=1)[0].cpu().numpy()
            
        score = calculate_dice(predicted_mask, actual_mask_np)
        total_dice += score
        valid_patches += 1
        
        print(f"Valid Tumor Patch {valid_patches} -> Dice Score: {score:.4f}")

    # 4. FINAL RESULT
    if valid_patches > 0:
        average_dice = total_dice / valid_patches
        print("\n" + "="*50)
        print(f"🎯 TRUE WHOLE TUMOR AVERAGE DICE SCORE: {average_dice:.4f} ({(average_dice*100):.1f}%)")
        print("="*50)
    else:
        print("No valid tumors found in this random sample. Run it again!")