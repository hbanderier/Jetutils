#!/bin/bash
#SBATCH --job-name="streamfunction"
#SBATCH --time=15:00:00
#SBATCH --account=aopp
#SBATCH --partition=standard
#SBATCH --qos=standard
#SBATCH --mem=50000
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1

srun uv run streamfunction.py $@