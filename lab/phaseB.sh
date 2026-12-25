#!/bin/bash
# the sealed test: runs once, after freeze3.py
cd /voxguard/lab; [ -f ../docs/08_Fingerprints_experiment_2_before_the_test.txt ] || { echo "not locked yet"; exit 1; }
ls ../raw/v3/ear_test_*.csv > /dev/null 2>&1 && { echo "the test was already opened"; exit 1; }
E=../models/ear3/a3/ear_4_64.onnx; two() { PART=0/2 python measure_all.py $1 $2 > ../raw/v3/m_$1_0.log 2>&1 & PART=1/2 python measure_all.py $1 $2 > ../raw/v3/m_$1_1.log 2>&1 & wait; tail -qn1 ../raw/v3/m_$1_*.log; }
two test $E; two test_clean -
PART=0/2 python measure_long.py $E > ../raw/v3/m_long_0.log 2>&1 & PART=1/2 python measure_long.py $E > ../raw/v3/m_long_1.log 2>&1 & wait; tail -qn1 ../raw/v3/m_long_*.log
