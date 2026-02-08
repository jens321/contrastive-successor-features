job_name=ppo_sb3_minihack_scaled
env_name=MiniHack-Room-Random-15x15-v0
max_episode_steps=50

for lr in 1e-4
do
    for batch_size in 64
    do
        for seed in 0 1
        do
            sbatch -A pnlp --job-name ${job_name}_${seed} scripts/rl/${job_name}.slurm $job_name $env_name $lr $batch_size $max_episode_steps
        done
    done
done
