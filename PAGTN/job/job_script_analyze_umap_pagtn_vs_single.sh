#!/bin/bash
#SBATCH --job-name=analyze_umap_pagtn_vs_single         
#SBATCH --output=log/output_analyze_umap_pagtn_vs_single.log   
#SBATCH --error=log/error_analyze_umap_pagtn_vs_single.log      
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
srun python src/analyze_embedding_metrics.py


#nvidia-smi

# Print completion message
echo "Job completed at $(date)"
