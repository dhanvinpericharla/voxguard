#!/bin/bash
# The training of version 4 with the exact settings.   usage: PY=python3 train4.sh 1|2|3
# Round 1 starts from the ear of version 3 (a3.pt). The collections, websites and people of dev4.py stay out, so that they can show what happens with unknown voices.
# Round 2 goes on with everything.
# Round 3 goes on with everything, 19,833 more pieces in the ways that were still difficult (windows4.py, hard4) and the finds of December 28, 07:00 (late4).
cd /voxguard/lab; PY=${PY:-python3}; export MALLOC_MMAP_THRESHOLD_=1073741824 MALLOC_TRIM_THRESHOLD_=1610612736; O=../models/ear4/run; mkdir -p $O; A=../models/ear3/run/a3.pt
if [ "$1" = 1 ]; then LEFT=$($PY -c "import sys; sys.path.insert(0, '/voxguard/lab'); import dev4; print(','.join(dev4.LEFT_AI + dev4.LEFT_REAL + dev4.LEFT_PERSON))"); [ -n "$LEFT" ] || exit 1; LOOKS=4 $PY tune4.py $O/b1.pt ${STEPS:-2400} 3e-5 $A train,new4,change4 "$LEFT" > $O/b1.log 2>&1; tail -n 4 $O/b1.log; fi
if [ "$1" = 2 ]; then LOOKS=3 $PY tune4.py $O/b2.pt ${STEPS:-1200} 2e-5 $O/b1.pt train,new4,change4 - > $O/b2.log 2>&1; tail -n 4 $O/b2.log; fi
if [ "$1" = 3 ]; then until [ -f ../raw/v3/late_ready ]; do sleep 3; done; PY=$PY bash make_windows4.sh late4 2; PY=$PY bash make_windows4.sh hard5 2; LOOKS=3 $PY tune4.py $O/b3.pt ${STEPS:-2800} 3e-5 $O/b2.pt train,new4,change4,hard4,hard5,late4 - > $O/b3.log 2>&1; tail -n 4 $O/b3.log; fi
