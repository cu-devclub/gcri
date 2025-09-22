#!/bin/bash
#SBATCH --job-name=debug         
#SBATCH --outputbug.log   
#SBATCH --error=log/error_debug.log      
#SBATCH --partition=gpu             
#SBATCH --qos=gpu40g24m             
#SBATCH --gres=gpu:7g.40gb:1       
#SBATCH --cpus-per-task=8           
#SBATCH --mem=8G                   
#SBATCH --time=2:00:00              

# Print some diagnostic information
echo "Job started on $(hostname) at $(date)"

# Activate the virtual environment
source venv/bin/activate

# Run your script
nvidia-smi

# Print completion message
echo "Job completed at $(date)"
