#!/bin/bash
#SBATCH --job-name=csf_discrete_minihack
#SBATCH --output=slurm_output/%x-%j.out
#SBATCH -N 1 #nodes
#SBATCH -n 1 #tasks
#SBATCH --cpus-per-task=10
#SBATCH --mem=40G
#SBATCH --time=0-23:59:59    # Run for 23:59:59 hours
#SBATCH --gres=gpu:1

job_name=$1
seed=$2
n_parallel=$3
dim_option=$4

# MiniHack-Room-15x15-v0
# MiniHack-Corridor-R2-v0

python3 -u -m run.train --run_group $job_name \
                        --env MiniHack-Corridor-R2-v0 \
                        --max_path_length 100 \
                        --seed $seed \
                        --traj_batch_size 8 \
                        --n_parallel $n_parallel \
                        --normalizer_type off \
                        --trans_optimization_epochs 50 \
                        --n_epochs_per_log 500 \
                        --n_epochs_per_eval 500 \
                        --n_epochs_per_save 10000 \
                        --sac_max_buffer_size 1000000 \
                        --algo csf_discrete \
                        --eval_record_video 1 \
                        --encoder 1 \
                        --use_discrete_sac 1 \
                        --sac_tau 1.0 \
                        --sac_min_buffer_size 1000 \
                        --sample_new_z 1 \
                        --num_negative_z 256 \
                        --log_sum_exp 1 \
                        --dim_option $dim_option \
                        # --infonce_lam 5.0 \
                        # --sample_cpu 0

exit 0