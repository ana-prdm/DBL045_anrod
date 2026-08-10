#!/bin/sh 

#BSUB -q hpc
#BSUB -J test2_tchar
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=4GB]"
#BSUB -M 5GB
#BSUB -W 24:00
#BSUB -o Output_%J.out
#BSUB -e Output_%J.err

#load conda
source /work3/s232119/anaconda3/etc/profile.d/conda.sh

#activate env
conda activate target-char

# execute
python _01_data_main2.py