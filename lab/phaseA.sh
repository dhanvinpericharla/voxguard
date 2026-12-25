#!/bin/bash
# measures everything that the clue judge and the limits need, one copy per processor
cd /voxguard/lab; two() { PART=0/2 python measure_all.py $1 $2 > ../raw/v3/m_$1_0.log 2>&1 & PART=1/2 python measure_all.py $1 $2 > ../raw/v3/m_$1_1.log 2>&1 & wait; tail -qn1 ../raw/v3/m_$1_*.log; }
rm -f ../raw/v3/clues_{fusion,clue_train,clue_clean}_*.csv ../raw/v3/ear*_fusion_*.csv
two fusion ../models/ear3/a2/ear_4_64.onnx,../models/ear3/a3/ear_4_64.onnx; two clue_train -; two clue_clean -
