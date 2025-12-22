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
wandb agent nanghtet-yae-chulalongkorn-university/gcri-Simple-GCN_src_multi_RI/zsd20wop

# Print completion message
echo "Job completed at $(date)"
