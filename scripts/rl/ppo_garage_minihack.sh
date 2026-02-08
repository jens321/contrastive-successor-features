job_name=ppo_garage_minihack
env=MiniHack-Room-Random-15x15-v0

for ent in 0.0
do
    for opt_grad_steps in 10
    do
        for seed in 0 1
        do
            sbatch -A pnlp --job-name ${job_name}_${seed} scripts/rl/${job_name}.slurm $job_name $seed $env $ent $opt_grad_steps
        done
    done
done