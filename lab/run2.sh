#!/bin/bash
# usage: run2.sh jobs.csv out_prefix [layers]     both processors listen
cd /voxguard/lab; export OMP_NUM_THREADS=1; for k in 0 1; do python hear.py $1 $2 $k 2 ${3:-12} > $2$k.log 2>&1 & done; wait; tail -n 2 $20.log $21.log
