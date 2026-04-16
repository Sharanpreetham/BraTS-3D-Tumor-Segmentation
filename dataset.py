import torch
from torch.utils.data import Dataset
import nibabel as nib
import numpy as np
import random
import os

class BraTSPatchDataset(Dataset):
    def __init__(self, patient_paths, patch_size=64, patches_per_patient=5):
        self.patient_paths = patient_paths
        
        # Smart handler: accepts either patch_size=64 or patch_size=(64, 64, 64)
        if isinstance(patch_size, int):
            self.patch_size = (patch_size, patch_size, patch_size)
        else:
            self.patch_size = patch_size
            
        self.patches_per_patient = patches_per_patient

    def __len__(self):
        # Extract multiple patches per patient to limit heavy file loading
        return len(self.patient_paths) * self.patches_per_patient

    def __getitem__(self, idx):
        # 1. Target the specific patient folder
        patient_idx = idx // self.patches_per_patient
        patient_path = self.patient_paths[patient_idx]
        pid = os.path.basename(patient_path)

        px, py, pz = self.patch_size

        # 2. LOAD ALL 4 MODALITIES (The Multi-Modal Upgrade)
        modalities = ['t1', 't1ce', 't2', 'flair']
        patch_channels = []

        for mod in modalities:
            mod_path = os.path.join(patient_path, f"{pid}_{mod}.nii")
            # Handle the .gz extension if the raw .nii doesn't exist
            if not os.path.exists(mod_path):
                mod_path += '.gz'
            
            mod_data = nib.load(mod_path).get_fdata()

            # Normalize ONLY the brain tissue (ignore the black background)
            brain_pixels = mod_data[mod_data > 0]
            if len(brain_pixels) > 0:
                mod_data = (mod_data - np.mean(brain_pixels)) / (np.std(brain_pixels) + 1e-8)
            
            patch_channels.append(mod_data)

        # Stack them together -> Shape becomes (4, Depth, Height, Width)
        full_img_stack = np.stack(patch_channels, axis=0)

        # Load the Ground Truth Mask
        seg_path = os.path.join(patient_path, f"{pid}_seg.nii")
        if not os.path.exists(seg_path):
            seg_path += '.gz'
        mask_data = nib.load(seg_path).get_fdata()

        # 3. THE RIGGED LOTTERY (Forced Sampling)
        x_dim, y_dim, z_dim = mask_data.shape
        tumor_coords = np.where(mask_data > 0)

        # FLIP THE COIN: 50% chance for a guaranteed tumor, 50% chance for random background
        if random.random() > 0.5 and len(tumor_coords[0]) > 0:
            # Heat-seeking missile: Pick a random pixel INSIDE the tumor
            rand_idx = random.randint(0, len(tumor_coords[0]) - 1)
            center_x = tumor_coords[0][rand_idx]
            center_y = tumor_coords[1][rand_idx]
            center_z = tumor_coords[2][rand_idx]
            
            # Convert center point to start coordinates
            start_x = center_x - (px // 2)
            start_y = center_y - (py // 2)
            start_z = center_z - (pz // 2)
        else:
            # Blind dart: Pick a random start coordinate anywhere
            start_x = random.randint(0, x_dim - px)
            start_y = random.randint(0, y_dim - py)
            start_z = random.randint(0, z_dim - pz)

        # SAFETY BOUNDARIES (Prevent the heat-seeking missile from slicing outside the brain)
        start_x = max(0, min(start_x, x_dim - px))
        start_y = max(0, min(start_y, y_dim - py))
        start_z = max(0, min(start_z, z_dim - pz))

        # 4. SLICE THE 4D CUBE
        # Notice we slice all 4 channels at once: [:, x, y, z]
        img_patch = full_img_stack[:, 
                                   start_x:start_x+px, 
                                   start_y:start_y+py, 
                                   start_z:start_z+pz]
                                   
        mask_patch = mask_data[start_x:start_x+px, 
                               start_y:start_y+py, 
                               start_z:start_z+pz]

        # 5. CONVERT TO PYTORCH TENSORS
        # We REMOVED unsqueeze() because the stack is already 4 channels deep!
        img_tensor = torch.tensor(img_patch, dtype=torch.float32)
        mask_tensor = torch.tensor(mask_patch, dtype=torch.long)

        return img_tensor, mask_tensor

# ==========================================
# TEST BLOCK: Prove it works locally
# ==========================================
if __name__ == "__main__":
    from torch.utils.data import DataLoader
    print("Testing the 4-Channel 3D Patch Data Loader...")
    
    # Update this to the actual path on your laptop
    path_to_data = r'C:\Users\preet\onedrive\desktop\proj@april\brats\BraTS20_Training_001'
    
    mock_patient_list = [path_to_data] 
    
    dataset = BraTSPatchDataset(mock_patient_list, patch_size=(64, 64, 64))
    dataloader = DataLoader(dataset, batch_size=1, shuffle=True)
    
    for img_batch, seg_batch in dataloader:
        print(f"Success! Model Input Shape (4-Channel): {img_batch.shape}")
        print(f"Success! Model Target Shape (Mask): {seg_batch.shape}")
        
        if img_batch.shape[1] == 4:
            print("✅ Tensor depth is 4. Ready for Multi-Modal training!")
        break