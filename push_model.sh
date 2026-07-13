#!/bin/bash

# Exit on any error
set -e

MODEL_NAME="gemma-4-E2B-it.litertlm"
DOWNLOAD_URL="https://huggingface.co/litert-community/gemma-4-E2B-it-litert-lm/resolve/main/gemma-4-E2B-it.litertlm"
PACKAGE_NAME="com.example.vision_moondream"
TARGET_DIR="/data/data/${PACKAGE_NAME}/app_flutter"
TARGET_PATH="${TARGET_DIR}/${MODEL_NAME}"
TEMP_DEVICE_PATH="/data/local/tmp/${MODEL_NAME}"

echo "=========================================================="
echo "On-Device Model Sideload Script"
echo "=========================================================="

# 1. Download model file locally if not present
if [ ! -f "$MODEL_NAME" ]; then
    echo "Downloading model file locally from Hugging Face..."
    echo "This file is ~2.4 GB, please wait..."
    curl -L -o "$MODEL_NAME" "$DOWNLOAD_URL"
    echo "Download completed!"
else
    echo "Found local copy of $MODEL_NAME, skipping download."
fi

# 2. Verify ADB connection
echo "Checking connected devices..."
adb devices

# 3. Create target directory inside private app storage
echo "Creating target app directory..."
adb shell "run-as ${PACKAGE_NAME} mkdir -p ${TARGET_DIR}"

# 4. Push model to temporary directory
echo "Uploading model to temporary device folder..."
adb push "$MODEL_NAME" "$TEMP_DEVICE_PATH"

# 5. Move model from temp folder into the private app storage
echo "Moving model into private application storage..."
adb shell "run-as ${PACKAGE_NAME} cp ${TEMP_DEVICE_PATH} ${TARGET_PATH}"

# 6. Clean up temporary file
echo "Cleaning up temporary files from device..."
adb shell "rm ${TEMP_DEVICE_PATH}"

echo "=========================================================="
echo "Success! Model successfully sideloaded to device."
echo "Application directory: ${TARGET_PATH}"
echo "=========================================================="
