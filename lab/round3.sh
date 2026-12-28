#!/bin/bash
# Round 3 of version 4 in one go: cut the new practice pieces, train, make the small website file, and let it listen to the recordings that nobody practiced with (fusion4).
# usage: PY=python3 round3.sh        writes raw/v3/ear_fusion4r3_*
cd /voxguard/lab; PY=${PY:-python3}; M=../models/ear4; R=../raw/v3
bash make_windows4.sh hard4 4; echo "pieces ready $(date +%H:%M:%S)"
bash train4.sh 3; echo "round 3 trained $(date +%H:%M:%S)"
export MALLOC_MMAP_THRESHOLD_=1073741824 MALLOC_TRIM_THRESHOLD_=1610612736; $PY -W ignore export3.py $M/run/b3.pt $M/b3 4 64 > $M/run/b3_export.log 2>&1; tail -n 1 $M/run/b3_export.log
cp $R/fusion4_jobs.csv $R/fusion4r3_jobs.csv
for k in 0 1; do CLUES=0 PART=$k/2 $PY -W ignore measure_all.py fusion4r3 $M/b3/ear_4_64.onnx > $R/m_fusion4r3_$k.log 2>&1 & done; wait; tail -qn1 $R/m_fusion4r3_*.log; echo "all done $(date +%H:%M:%S)"
