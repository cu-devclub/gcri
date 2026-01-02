#!/bin/bash
#SBATCH --job-name=gnn_gcri         
#SBATCH --output=gnn_gcri_40gb.log   
#SBATCH --error=gnngcri_40gb_error.log      
#SBATCH --partition=gpu             
#SBATCH --qos=gpu40g24m             
#SBATCH --gres=gpu:7g.40gb:1       
#SBATCH --cpus-per-task=8           
#SBATCH --mem=48G                   
#SBATCH --time=96:00:00             

# Print some diagnostic information
echo "Job started on $(hostname) at $(date)"

# Activate the virtual environment
source venv/bin/activate

# Run your script
nvidia-smi
srun python src/multi_RI/optuna_sweep_train.py
nvidia-smi

# Print completion message
echo "Job completed at $(date)"
