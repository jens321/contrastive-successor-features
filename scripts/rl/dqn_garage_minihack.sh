job_name=dqn_garage_minihack

for seed in 0 1
do
    sbatch -A pnlp --job-name ${job_name}_${seed} scripts/rl/${job_name}.slurm $job_name $seed 8
done
