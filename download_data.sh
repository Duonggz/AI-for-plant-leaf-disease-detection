#!/bin/bash
set -e

FILE_ID="1bdFju4Ym43YAou9N4pyFgJvSMbQZ1Qet"
OUTPUT="dataset.zip"
DATASET_ROOT="dataset"
TARGET_DIR="$DATASET_ROOT/PlantVillage"

echo "Downloading dataset..."

pip install -q gdown

gdown "https://drive.google.com/uc?id=$FILE_ID" -O "$OUTPUT"

echo "Extracting..."
mkdir -p "$DATASET_ROOT"
unzip -q "$OUTPUT" -d "$DATASET_ROOT"

rm "$OUTPUT"

if [ ! -d "$TARGET_DIR" ]; then
    EXTRACTED_DIRS=$(find "$DATASET_ROOT" -mindepth 1 -maxdepth 1 -type d)
    NUM_DIRS=$(echo "$EXTRACTED_DIRS" | grep -c . || true)
    if [ "$NUM_DIRS" -eq 1 ]; then
        mv "$EXTRACTED_DIRS" "$TARGET_DIR"
        echo "Renamed extracted folder to $TARGET_DIR"
    else
        echo "WARNING: could not auto-detect a single extracted folder."
        echo "Please verify manually that class-labeled subfolders end up at: $TARGET_DIR"
    fi
fi

echo "Done! Dataset ready at: $TARGET_DIR"