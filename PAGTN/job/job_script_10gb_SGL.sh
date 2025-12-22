#!/bin/bash
#SBATCH --job-name=output_Inference         
#SBATCH --output=log/output_Inference_SGL.log   
#SBATCH --error=log/error_Inference_SGL.log      
#SBATCH --partition=gpu             
#SBATCH --qos=gpu10gh             
#SBATCH --gres=gpu:2g.10gb:1       
#SBATCH --cpus-per-task=8           
#SBATCH --mem=48G                       
#SBATCH --time=96:00:00             

# Print some diagnostic information
echo "Job started on $(hostname) at $(date)"

# Activate the virtual environment
source venv/bin/activate

# Run your script
#nvidia-smi
srun python src/single_task/evaluate_single_task_kfold.py \
    wandb_log/GCRI-PAGTN-SINGLE/44p7i950/checkpoints/epoch=911-step=17328.ckpt \
    data/featurized/P-VAN-RAMP-G-C-P-TRAIN \
    data/splits/shared_splits.json \
    --task P-VAN \
    --fold 4

#nvidia-smi

# Print completion message
echo "Job completed at $(date)"

