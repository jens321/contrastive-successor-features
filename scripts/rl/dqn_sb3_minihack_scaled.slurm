#!/bin/bash
#SBATCH --job-name=dqn_sb3_minihack_scaled
#SBATCH --output=slurm_output/%x-%j.out
#SBATCH -N 1 #nodes
#SBATCH -n 1 #tasks
#SBATCH --cpus-per-task=2
#SBATCH --mem=40G
#SBATCH --time=0-23:59:59    # Run for 23:59:59 hours
#SBATCH --gres=gpu:1

job_name=$1
env=$2
lr=$3
batch_size=$4
max_episode_steps=$5

# MiniHack-Room-15x15-v0
# MiniHack-Corridor-R2-v0

WANDB_ENTITY=jtuyls python3 -u -m run.train_dqn_sb3_scaled --total_time_steps 10_000_000 \
                                --learning_rate $lr \
                                --env_name $env \
                                --batch_size $batch_size \
                                --max_episode_steps $max_episode_steps \


exit 0