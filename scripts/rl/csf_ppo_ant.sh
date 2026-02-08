job_name=csf_ppo_ant
env=ant

for ent in 0.0 0.01 0.1
do
    for opt_grad_steps in 50 100
    do
        for seed in 0 1
        do
            sbatch -A pnlp --job-name ${job_name}_${seed} scripts/rl/${job_name}.slurm $job_name $seed $env $ent $opt_grad_steps
        done
    done
done