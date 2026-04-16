import torch.nn as nn
import torch

class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-6):
        super(DiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, predict, target):
        # Convert target to one-hot for multi-class comparison
        # predict shape: [Batch, Classes, D, H, W]
        # target shape: [Batch, D, H, W]
        
        num_classes = predict.shape[1]
        dice = 0
        
        # Apply Softmax to turn logits into probabilities [0, 1]
        predict = torch.softmax(predict, dim=1)

        for i in range(num_classes):
            # Isolate each class (Background, Edema, etc.)
            p = predict[:, i, ...]
            t = (target == i).float()
            
            intersection = (p * t).sum()
            union = p.sum() + t.sum()
            
            dice += (2. * intersection + self.smooth) / (union + self.smooth)
            
        return 1 - (dice / num_classes)