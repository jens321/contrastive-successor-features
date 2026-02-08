#!/bin/bash
#SBATCH --job-name=csf_ppo_ant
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
                        --max_path_length 200 \
                        --seed $seed \
                        --traj_batch_size 64 \
                        --trans_minibatch_size 64 \
                        --n_parallel 8 \
                        --normalizer_type preset \
                        --trans_optimization_epochs $opt_grad_steps \
                        --n_epochs_per_log 50 \
                        --n_epochs_per_eval 50 \
                        --n_epochs_per_save 10000 \
                        --sac_max_buffer_size 1000000 \
                        --algo csf_ppo \
                        --eval_record_video 1 \
                        --policy_type gaussian \
                        --use_gpu 1 \
                        --sac_discount 0.99 \
                        --common_lr 0.00025 \
                        --alpha $ent \
                        --sample_new_z 1 \
                        --num_negative_z 256 \
                        --log_sum_exp 1 \
                        --infonce_lam 1.0 \
                        --dim_option 2 \
                        --discrete 0 \

exit 0