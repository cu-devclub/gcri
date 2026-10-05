#!/bin/bash

set -ex
export CUBLAS_WORKSPACE_CONFIG=:6:8


best_model_file="model_path/est_model_weight.pth"

for d in 'Cao_HILIC_6' \
         'Eawag_XBridgeC8_364' \
         'FEM_lipids_72' \
         'FEM_long_42' \
         'FEM_short_73' \
         'IPB_Halle_82' \
         'LIFE_new_84' \
         'LIFE_old_94' \
         'MTBLS87_47' \
         'UniToyama_Atlantis_43'
do
        for s in   2 3 4  6 7 8 9
        do CUDA_VISIBLE_DEVICES= /zhangshuai/software/anaconda3/envs/dgl/bin/python transfer_learning.py \
                --seed=$s \
                --dataset=$d \
                --best_model_file=$best_model_file
        done

done


best_model_file="no"

for d in 'Cao_HILIC_6' \
         'Eawag_XBridgeC8_364' \
         'FEM_lipids_72' \
         'FEM_long_42' \
         'FEM_short_73' \
         'IPB_Halle_82' \
         'LIFE_new_84' \
         'LIFE_old_94' \
         'MTBLS87_47' \
         'UniToyama_Atlantis_43'
do
        for s in   2 3 4  6 7 8 9
        do CUDA_VISIBLE_DEVICES= /zhangshuai/software/anaconda3/envs/dgl/bin/python transfer_learning.py \
                --seed=$s \
                --dataset=$d \
                --best_model_file=$best_model_file
        done

done
