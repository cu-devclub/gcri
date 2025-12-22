#!/bin/bash
#SBATCH --job-name=evaluate-multi-task        
#SBATCH --output=output-multi-task.log   
#SBATCH --error=error-multi-task.log      
#SBATCH --partition=gpu             
#SBATCH --qos=gpu20gh             
#SBATCH --gres=gpu:3g.20gb:1       
#SBATCH --cpus-per-task=8           
#SBATCH --mem=48G                   
#SBATCH --time=96:00:00 


# Print some diagnostic information
echo "Job started on $(hostname) at $(date)"

# Activate the virtual environment
source venv/bin/activate

# Run your script
nvidia-smi
srun python src/multi_RI/evaluate_gcn_multitask_kfold.py \
    outputs/simplegcn_kfold/fold3/best.ckpt \
    data/ALL-KVVAN-ISORAMP/ALL-KVVAN-ISORAMP-G-C-P-TRAIN.csv \
    outputs/splits/simplegcn_5folds.json \
    --fold 3

# Print completion message
echo "Job completed at $(date)"
