#!/bin/bash
# after the second training round: practice windows in studio style, small file of the ear, a full check
cd /voxguard/lab; W=../raw/v3/win; export OMP_NUM_THREADS=1
while pgrep -f "tune.py ../models/ear3/run/a2.pt" > /dev/null; do sleep 5; done
python windows.py 0 2 3200 $W/studio studio > $W/studio_0.log 2>&1 & python windows.py 1 2 3200 $W/studio studio > $W/studio_1.log 2>&1 & wait
for k in 0 1; do for e in npy scale.npy json; do mv $W/studio_$k.$e $W/train_$((6 + k)).$e; done; done
OMP_NUM_THREADS=2 python export3.py ../models/ear3/run/a2.pt ../models/ear3/a2 4 64 > ../models/ear3/run/a2_export.log 2>&1
tail -qn1 $W/studio_*.log; tail -3 ../models/ear3/run/a2_export.log
