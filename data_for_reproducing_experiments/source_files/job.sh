#!/bin/bash

#SBATCH --partition gpgpu                   # tell it to run on GPU
#SBATCH --account geos_gpgpu
#SBATCH --gres=gpu:t4:1

#SBATCH --job-name=IGM                # Job name
#SBATCH -o out-%j.out                  # Name of standard output file
#SBATCH -e err-%j.err                  # Name of standard error file    
#SBATCH --time=5:00:00               # Time limit in the form days-hours:minutes:seconds
#SBATCH --mem=4G                       # Memory required - max 256

### my script
source /opt/conda/etc/profile.d/conda.sh
conda activate igm_oggm
igm_run