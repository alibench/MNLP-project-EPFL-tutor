#!/bin/bash

cd "$(dirname "$0")/train_quantized" || exit 1

for script in *.py; do
  echo "Launching $script..."
  python3 "$script"
  if [ $? -ne 0 ]; then
    echo "Error executing: $script"
    exit 1
  fi
done

echo "All script have been executed."
