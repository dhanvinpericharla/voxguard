#!/bin/bash
# last training round: everything, also the sources that were left out before, and the studio practice windows
cd /voxguard/lab; while [ ! -f ../models/ear3/a2/ear_4_64.json ] || pgrep -f export3.py > /dev/null; do sleep 3; done
python eval3.py ../models/ear3/run/a2.pt > ../models/ear3/run/a2_check.log 2>&1
LOOKS=1 python tune.py ../models/ear3/run/a3.pt 0.7 8 2e-5 ../models/ear3/run/a2.pt - - > ../models/ear3/run/a3.log 2>&1
python eval3.py ../models/ear3/run/a3.pt > ../models/ear3/run/a3_check.log 2>&1; python export3.py ../models/ear3/run/a3.pt ../models/ear3/a3 4 64 > ../models/ear3/run/a3_export.log 2>&1; tail -3 ../models/ear3/run/a3_export.log
