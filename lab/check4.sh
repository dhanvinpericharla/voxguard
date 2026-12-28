#!/bin/bash
# After both training rounds: make the small website files of the ears and let them listen to the recordings that decide about limits and joining (fusion4). All ears and the clue judge hear exactly the same sounds.
# usage: PY=python3 check4.sh        writes raw/v3/ear_fusion4_* (round 1), earb_fusion4_* (version 3), earc_fusion4_* (round 2) and clues_fusion4_*
cd /voxguard/lab; PY=${PY:-python3}; M=../models/ear4; [ -f $M/run/b2.pt ] || bash train4.sh 2; export MALLOC_MMAP_THRESHOLD_=1073741824 MALLOC_TRIM_THRESHOLD_=1610612736
for r in 1 2; do $PY -W ignore export3.py $M/run/b$r.pt $M/b$r 4 64 > $M/run/b${r}_export.log 2>&1; tail -n 1 $M/run/b${r}_export.log; done
$PY dev4.py jobs; $PY fuse4.py jobs
for k in 0 1; do PART=$k/2 $PY -W ignore measure_all.py fusion4 $M/b1/ear_4_64.onnx,../models/ear3/a3/ear_4_64.onnx,$M/b2/ear_4_64.onnx > ../raw/v3/m_fusion4_$k.log 2>&1 & done; wait; tail -qn1 ../raw/v3/m_fusion4_*.log
