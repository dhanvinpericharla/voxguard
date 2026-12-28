#!/bin/bash
# The sealed test of experiment 3: runs once, after freeze4.py. Version 4 and version 3 hear exactly the same sounds. The noise of the loud places comes from the noises that were never used in the practice.
# usage: PY=python3 run_test4.sh ear_of_version_4.onnx
cd /voxguard/lab; PY=${PY:-python3}; [ -f ../docs/10_Fingerprints_experiment_3_before_the_test.txt ] || { echo "not locked yet"; exit 1; }
ls ../raw/v3/ear_test4_*.csv > /dev/null 2>&1 && { echo "the test was already opened"; exit 1; }
export NOISE_DIR=/voxguard/raw/ms-snsd/noise_test MALLOC_MMAP_THRESHOLD_=4294967296 MALLOC_TRIM_THRESHOLD_=17179869184
for k in 0 1; do PART=$k/2 $PY measure_all.py test4 $1,../models/ear3/a3/ear_4_64.onnx > ../raw/v3/m_test4_$k.log 2>&1 & done; wait; tail -qn1 ../raw/v3/m_test4_*.log
