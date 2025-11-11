#!/bin/bash
# Script to generate Maximization files for concept visualizations

MODEL_NAME="yolov6"
DATASET_NAME="coco2017"
CHECKPOINT="models/checkpoints/yolov6s_ckpt.pt"

echo "Generating Maximization files for concept visualizations..."
echo "This may take a while depending on your dataset size."
echo ""

# Set lower detection threshold to ensure more detections pass
export LCRP_DET_THRESH=0.05

# Set memory optimization
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:64

# Run glocal analysis with settings optimized for Maximization generation
python -m experiments.glocal_analysis \
  --model_name "$MODEL_NAME" \
  --dataset_name "$DATASET_NAME" \
  --split val \
  --checkpoint "$CHECKPOINT" \
  --batch_size 1 \
  --img_size 320 \
  --save_every 1

echo ""
echo "Checking if Maximization files were generated..."
python check_maximization_files.py "$MODEL_NAME" "$DATASET_NAME" "backbone.ERBlock_5.0.rbr_dense.conv"

