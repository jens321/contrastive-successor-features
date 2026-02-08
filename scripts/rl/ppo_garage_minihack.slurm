#!/bin/bash
#SBATCH --job-name=ppo_garage_minihack
#SBATCH --output=slurm_output/%x-%j.out
#SBATCH -N 1 #nodes
#SBATCH -n 1 #tasks
#SBATCH --cpus-per-task=10
#SBATCH --mem=40G
#SBATCH --time=0-23:59:59    # Run for 23:59:59 hours
#SBATCH --gres=gpu:1

job_name=$1
seed=$2
env=$3
ent=$4
opt_grad_steps=$5

python3 -u -m run.train --run_group ${job_name}_${env}_ent_${ent}_steps_${opt_grad_steps} \
                        --env $env \
                        --max_path_length 50 \
                        --seed $seed \
                        --traj_batch_size 64 \
                        --trans_minibatch_size 64 \
                        --n_parallel 8 \
                        --normalizer_type off \
                        --trans_optimization_epochs $opt_grad_steps \
                        --n_epochs_per_log 50 \
                        --n_epochs_per_eval 50 \
                        --n_epochs_per_save 10000 \
                        --sac_max_buffer_size 1000000 \
                        --algo ppo \
                        --eval_record_video 1 \
                        --policy_type categorical \
                        --encoder 1 \
                        --use_gpu 1 \
                        --sac_discount 0.99 \
                        --common_lr 0.0001 \
                        --alpha $ent \
                        --model_master_dim 64 \
                        --model_master_nonlinearity tanh

exit 0