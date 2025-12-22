#!/bin/bash
#SBATCH --job-name=CrP2B12R2
#SBATCH --output=log/output_CrP2B12R2.log
#SBATCH --error=log/error_CrP2B12R2.log
#SBATCH --partition=gpu
#SBATCH --qos=gpu40g24m
#SBATCH --gres=gpu:7g.40gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=96:00:00

echo "=========================================="
echo "SLURM_JOB_ID = $SLURM_JOB_ID"
echo "SLURM_JOB_NAME = $SLURM_JOB_NAME"
echo "SLURM_NODELIST = $SLURM_NODELIST"
echo "=========================================="
echo "Job started on $(hostname) at $(date)"
echo ""

# --- Select a free GPU ---
FREE_GPU=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits \
  | awk '{print NR-1, $1}' | sort -nk2 | awk '$2 < 10000 {print $1; exit}')
export CUDA_VISIBLE_DEVICES=$FREE_GPU

echo ">>> Selected GPU: $CUDA_VISIBLE_DEVICES"
nvidia-smi -i $CUDA_VISIBLE_DEVICES
echo ""

# --- Activate your virtual environment ---
source venv/bin/activate
echo "Python: $(which python)"
python --version
echo ""

# --- Run your training under SRUN with GPU export ---
echo "Starting training on GPU $CUDA_VISIBLE_DEVICES..."
srun --mpi=none --export=ALL,CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES,LOCAL_RANK=0 \
     python src/single_task/main.py

# --- After training ---
echo ""
nvidia-smi -i $CUDA_VISIBLE_DEVICES
echo "Job completed at $(date)"

