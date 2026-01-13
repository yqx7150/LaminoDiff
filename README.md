# LaminoDiff: Artifact-Free Computed Laminography in Non-Destructive Testing via Diffusion Model

This repository contains the official PyTorch implementation for the paper **"LaminoDiff: Artifact-Free Computed Laminography in Non-Destructive Testing via Diffusion Model"**.

Our framework utilizes a diffusion model to effectively remove artifacts in Computed Laminography (CL), enabling high-quality 3D reconstruction for non-destructive testing of printed circuit boards (PCBs).

## 📂 Repository Structure

* **`LaminoDiff_sample.py`**: The main testing script for running inference using the pre-trained model.
* **`checkpoint/`**: Directory containing the pre-trained model weights.
  * [Download Checkpoints (Google Drive)](https://drive.google.com/drive/folders/1SsyPW67Ll_YS0TEBKAayUjm-6rOdkUcb)
* **`mpcb/`**: Contains sample test images (synthetic PCB phantoms) to verify the code.
  * [Download Sample Data (Google Drive)](https://drive.google.com/drive/folders/19IjeGIRhUojw7uoSGXmeI5EjEpIPwF5D)
