#!/bin/bash
#SBATCH -t 0-24:00
#SBATCH -c 1
#SBATCH --mem 16G
#SBATCH --array=0-32%20 # 33 tasks (11 configs x 3 seeds), at most 20 running
#SBATCH --job-name mdp_benchmark # Job name
#SBATCH -o /mnt/vstor/SOM_CCCC_JGS25/sayyar/remarc/log/slurm/%x_%A_%a.out # %A = array job id, %a = task id
#SBATCH -e /mnt/vstor/SOM_CCCC_JGS25/sayyar/remarc/log/slurm/%x_%A_%a.err
#SBATCH --mail-user=ssa163@case.edu
#SBATCH --mail-type=BEGIN,FAIL,END

cd /mnt/vstor/SOM_CCCC_JGS25/sayyar/remarc/

source .venv/bin/activate

export OPENBLAS_NUM_THREADS=1 # keep numpy/scipy on the 1 allocated core

python examples/mdp_benchmark.py --task "$SLURM_ARRAY_TASK_ID"
