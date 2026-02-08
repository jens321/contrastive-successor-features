job_name=csf_discrete_minihack

for dim_option in 4 8 16
do
    for seed in 0 1
    do
        sbatch -A pnlp --job-name ${job_name}_${seed} scripts/rl/${job_name}.slurm $job_name $seed 8 $dim_option
    done
done
