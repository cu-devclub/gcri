#!/bin/bash
#SBATCH --job-name=NPKV_VIS         
#SBATCH --output=log/output_vis.log    
#SBATCH --error=log/error_vis.log      
#SBATCH --partition=gpu             
#SBATCH --qos=gpu40g24m           
#SBATCH --gres=gpu:7g.40gb:1        
#SBATCH --cpus-per-task=8        
#SBATCH --mem=32G                 
#SBATCH --time=1:00:00       

# Print some diagnostic information
echo "Job started on $(hostname) at $(date)"

# Activate the virtual environment
source venv/bin/activate

# Run your script
python src/single_task/visualize.py

# Print completion message
echo "Job completed at $(date)"
