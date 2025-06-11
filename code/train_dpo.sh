#!/bin/bash
set -e

echo "=== [Step 0.5] Installing/upgrading pip and requirements ==="
python -m pip install --upgrade pip
pip install --upgrade -r requirements.txt

echo "=== [Step 1] Generating stack DPO dataset ==="
python stack_prep.py

echo "=== [Step 2] Generating M1 preference DPO dataset ==="
python m1_pref_prep.py

echo "=== [Step 3] Generating SHP dataset ==="
python shp_prep.py

echo "=== [Step 4] Generating STEM DPO dataset ==="
python stem_dpo_prep.py

echo "=== [Step 5] Merging all datasets ==="
python merge_dataset.py

echo "=== [Step 6] Starting DPO training ==="
python train_dpo.py

echo "✅ All steps completed successfully!"
