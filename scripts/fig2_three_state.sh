#!/bin/bash
#SBATCH -t 0-24:00
#SBATCH -c 8
#SBATCH --mem 64G # SHEPHERD L=100 builds four dense 10000x10000 expm matrices
#SBATCH --array=0-1 # task 0: dt=1, task 1: dt=10
#SBATCH --job-name fig2_three_state # Job name
#SBATCH -o /mnt/vstor/SOM_CCCC_JGS25/sayyar/remarc/log/slurm/%x_%A_%a.out # %A = array job id, %a = task id
#SBATCH -e /mnt/vstor/SOM_CCCC_JGS25/sayyar/remarc/log/slurm/%x_%A_%a.err
#SBATCH --mail-user=ssa163@case.edu
#SBATCH --mail-type=BEGIN,FAIL,END

cd /mnt/vstor/SOM_CCCC_JGS25/sayyar/remarc/

source .venv/bin/activate

DTS=(1 10)
python examples/fig2_three_state.py --dt "${DTS[$SLURM_ARRAY_TASK_ID]}"
