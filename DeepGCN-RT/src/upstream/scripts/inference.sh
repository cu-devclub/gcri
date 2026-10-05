#!/bin/bash

set -ex
script=`realpath -s $`
exec_dir=`dirname $script`
cd $exec_dir
export CUBLAS_WORKSPACE_CONFIG=:6:8


for name in "normal_GCN" "GCN_edge" "GCN_edge_residual" "DeepGCN-RT"
do
  for s in  2 3
  do

    for num_of_layer in 3  8 6
    do
    CUDA_VISIBLE_DEVICES= /zhangshuai/software/anaconda3/envs/dgl/bin/python train.py \
            --model_name=$name \
            --seed=$s \
            --num_layers=$num_of_layer \
            --inference \
            --best_ckpt="model_path/est_model_weight.pth"
    done
  done
done




