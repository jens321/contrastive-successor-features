# Configs
job_name=dqn_minihack
seed=0

# Run command
python3 -u -m run.train --run_group $job_name \
                        --env MiniHack-Room-Random-5x5-v0 \
                        --max_path_length 50 \
                        --seed $seed \
                        --traj_batch_size 8 \
                        --n_parallel 8 \
                        --normalizer_type off \
                        --trans_optimization_epochs 1 \
                        --trans_minibatch_size 32 \
                        --n_epochs_per_log 50 \
                        --n_epochs_per_eval 50 \
                        --n_epochs_per_save 10000 \
                        --sac_max_buffer_size 1000000 \
                        --algo dqn \
                        --eval_record_video 1 \
                        --encoder 1 \
                        --use_discrete_sac 1 \
                        --sac_tau 1.0 \
                        --sac_min_buffer_size 1000 \
                        --common_lr 1e-4 \
                        --model_master_dim 128 \
                        --model_master_num_layers 1 \
                        # --sample_cpu 0