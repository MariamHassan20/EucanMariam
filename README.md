# EucanMariam: Weakly-supervised Mammogram TN Classification

This repository contains a clean implementation of Exp12 from our GLAM-based pipeline for classifying Triple Negative (TN) breast cancer from mammograms using weakly-supervised deep learning.

## Features
- Custom ResNet-V2 backbone
- Global-Local Activation Maps (GLAM) with spatial attention
- Saliency-guided loss
- Binary classification: Triple Negative (TN) vs Non-TN

## Quick Start
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Prepare your data in the expected format (see `dataset.py`).
3. Train or evaluate:
   ```bash
   python main.py --mode train --config config.py
   python main.py --mode eval --config config.py --checkpoint <ckpt_path>
   ```

## File Structure
- `main.py`      — Entry point for training/evaluation
- `model.py`     — Model architecture (GLAM + attention)
- `dataset.py`   — Data loading utilities
- `utils.py`     — Helper functions
- `config.py`    — Experiment configuration
- `requirements.txt` — Python dependencies

## Citation
If you use this code, please cite our paper.
