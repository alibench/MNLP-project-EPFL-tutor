#!/bin/bash

# Navigate to the script's directory
cd "$(dirname "$0")" || exit 1

# Enter the train_quantized directory
cd train_quantized || exit 1

# install required Python packages
pip install -U transformers==4.51.3 accelerate datasets huggingface_hub

# Uninstall existing AWQ installation if any
pip uninstall -y awq

# Remove any existing AutoAWQ clone
rm -rf AutoAWQ

# Clone the specific version of AutoAWQ
git clone -b v0.2.9 https://github.com/casper-hansen/AutoAWQ.git

# Install AutoAWQ
pip install ./AutoAWQ

# Run all Python scripts in the current directory
for script in *.py; do
  echo "Launching $script..."
  python3 "$script"
  if [ $? -ne 0 ]; then
    echo "Error while executing: $script"
    exit 1
  fi
done

echo "All scripts have been executed successfully."
