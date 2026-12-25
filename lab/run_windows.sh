#!/bin/bash
# prepares all practice windows, two workers at a time
cd /voxguard/lab; W=/voxguard/raw/v3/win; mkdir -p $W; export OMP_NUM_THREADS=1
two() { python windows.py $1 $3 $4 $W/$5 $5 > $W/$5_$1.log 2>&1 & python windows.py $2 $3 $4 $W/$5 $5 > $W/$5_$2.log 2>&1 & wait; }
two 0 1 2 1300 val; two 0 1 2 0 dev; two 0 1 4 24000 train; two 2 3 4 24000 train; tail -qn1 $W/*.log
