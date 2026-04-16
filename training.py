import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from dataset import BraTSPatchDataset
from model import UNet3D
from loss import DiceLoss

# 1. SETUP
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Training on: {device}")

# Point to your single patient folder for the local test
train_folders = [r'C:\Users\preet\onedrive\desktop\proj@april\brats\BraTS20_Training_001']
dataset = BraTSPatchDataset(train_folders)
loader = DataLoader(dataset, batch_size=1, shuffle=True)

# THE FIX: Tell the model to expect 4 input channels (T1, T1ce, T2, FLAIR)
# and output 4 class channels (Background, Necrotic, Edema, Enhancing)
model = UNet3D(in_channels=4, out_channels=4).to(device)

optimizer = optim.Adam(model.parameters(), lr=1e-4)
criterion = DiceLoss() 

# 2. THE LOOP
print("Starting Multi-Modal 4-Channel plumbing test...")
model.train()

for epoch in range(1): # Just 1 epoch for the test
    for i, (images, masks) in enumerate(loader):
        images, masks = images.to(device), masks.to(device)
        
        # Forward pass
        outputs = model(images)
        loss = criterion(outputs, masks)
        
        # Backward pass (The actual learning)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        print(f"Batch {i} complete. Loss: {loss.item():.4f}")

print("Training plumbing is functional! Ready for the cloud.")