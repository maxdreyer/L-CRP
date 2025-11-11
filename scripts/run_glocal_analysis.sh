# python3 -m experiments.glocal_analysis --model_name yolov5 --dataset_name coco2017 --batch_size 8
python3 -m experiments.glocal_analysis --model_name yolov6 --dataset_name coco2017 --batch_size 8
# python3 -m experiments.glocal_analysis --model_name unet --dataset_name cityscapes --batch_size 14
# python3 -m experiments.glocal_analysis --model_name deeplabv3plus --dataset_name voc2012 --batch_size 5

# python3 -m experiments.glocal_analysis \
#   --model_name unet \
#   --dataset_name /work/pnaray2s/work_ws/L-CRP/datasets/custom_test \
#   --batch_size 2

# python3 -m experiments.glocal_analysis   --model_name unet   --dataset_name custom   --dataset_root /work/pnaray2s/work_ws/L-CRP/datasets/custom_test   --checkpoint "/work/pnaray2s/work_ws/L-CRP/models/checkpoints/data_processed_citypark_25m_H1_Experiments_citypark_synthetic_25m_pretrained_unet_unet_miou0.5013_epoch60_best.pth" --batch_size 2

# python -m experiments.glocal_analysis   --model_name unet   --dataset_name cityscapes   --dataset_root datasets/cityscapes   --split val   --batch_size 2