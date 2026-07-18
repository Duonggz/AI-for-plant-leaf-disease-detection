#!/bin/bash

FILE_ID="1bdFju4Ym43YAou9N4pyFgJvSMbQZ1Qet"
OUTPUT="dataset.zip"

echo "Downloading dataset..."

pip install gdown

gdown https://drive.google.com/uc?id=$FILE_ID -O $OUTPUT

echo "Unzipping..."
unzip $OUTPUT -d data

rm $OUTPUT

echo "Done!"