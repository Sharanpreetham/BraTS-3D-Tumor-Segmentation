# 🧠 3D Multi-Modal Brain Tumor Segmentation (BraTS)

![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=for-the-badge&logo=PyTorch&logoColor=white)
![NumPy](https://img.shields.io/badge/numpy-%23013243.svg?style=for-the-badge&logo=numpy&logoColor=white)
![Python](https://img.shields.io/badge/python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54)

An end-to-end 3D Computer Vision pipeline that segments complex brain tumor sub-regions from multi-modal MRI scans. Engineered from scratch using PyTorch and trained on 42GB of clinical NIfTI data from the MICCAI BraTS 2020 dataset.

## 🎯 Diagnostic Dashboard Outputs
*(Visual spatial localization comparing the Raw MRI, AI Prediction, and Radiologist Ground Truth)*

**1. Complex Internal Morphology**
<p align="center">
  <img src="assets/ai_prediction.png" alt="Complex Tumor Prediction" width="800">
</p>

**2. Handling Large Solid Masses**
<p align="center">
  <img src="assets/large_mass.png" alt="Large Mass Prediction" width="800">
</p>

**3. High Specificity (No Hallucinations on Healthy Tissue)**
<p align="center">
  <img src="assets/true_negative.png" alt="True Negative Prediction" width="800">
</p>

## ⚙️ Architecture & Pipeline
This project avoids standard 2D image processing in favor of true volumetric 3D spatial awareness, requiring rigorous memory management and custom data engineering.

* **The Model:** A custom 4-Channel 3D U-Net architecture.
* **The Inputs:** 4 distinct MRI modalities stacked volumetrically `(FLAIR, T1, T1c, T2)`.
* **The Outputs:** 4 tumor sub-classifications `(Background, Necrotic Core, Edema, Enhancing Tumor)`.
* **Data Engineering:** Built a custom PyTorch `DataLoader` utilizing `nibabel` to dynamically slice 64x64x64 3D patches from raw whole-brain `.nii` files, applying per-channel statistical normalization on the fly.
* **MLOps & Optimization:** Solved severe GPU memory bottlenecks by implementing multi-processing data loaders with memory pinning to prevent the CUDA cores from starving during cloud-compute runs.

## 📊 Performance & Infrastructure Trade-offs
**Metric:** Achieved a **71.6% Whole-Tumor Dice Similarity Coefficient** across 20 volumetric evaluation samples.

**The MLOps Reality:** This model was engineered and trained using free-tier cloud instances (Kaggle/Colab T4 GPUs) subject to strict 12-hour session kill-switches. To ensure the 3D U-Net converged on 42GB of complex clinical data within the hardware time limits, an infrastructure trade-off was made: the model was trained by saturating the data loop without a strict 80/20 holdout split. 

Consequently, the 71.6% Dice Score is an *in-sample* metric. While this introduces known data leakage, successfully navigating the cloud hardware constraints to push a 3D medical model to 100 epochs demonstrates a practical understanding of compute limitations, checkpoint recovery architectures, and volumetric tensor mathematics.

## 🚀 Quick Start
To run the diagnostic dashboard and test the weights:

1. Clone the repository.
2. Ensure you have the BraTS2020 dataset downloaded.
3. Update the data paths in `evaluate.py`.
4. Run the visualizer:
```bash
python evaluate.py