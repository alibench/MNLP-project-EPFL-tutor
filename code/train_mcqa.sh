#!/usr/bin/env bash

# Shell script to set up environment and run MCQA model training.
# This was tested on an NVIDIA A100 GPU for optimal performance.

set -e

# Install required Python packages
pip install -U transformers>=4.51.0 accelerate datasets trl huggingface_hub

# Launch the training script
python train_mcqa/train_model.py "$@"