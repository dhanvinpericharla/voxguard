#!/bin/bash
# The steps of the night of December 28, one after the other, without a break: wait for the practice pieces, make the voice-changer copies, cut them, train round 1.
cd /voxguard; PY=${PY:-python3}; until [ $(ls raw/v3/win/new4_[0-9].json 2>/dev/null | wc -l) -ge 6 ]; do sleep 5; done; echo "practice pieces ready $(date +%H:%M:%S)"
for k in 0 1; do OMP_NUM_THREADS=1 timeout ${CHANGE:-780} $PY lab/voice_change4.py $k 2 > /tmp/vc4_$k.log 2>&1 & done; wait; echo "voice changer done $(date +%H:%M:%S), $(cat raw/v3/index/clones4_[23].csv | wc -l) lines"
$PY lab/master4.py > /tmp/master4.log 2>&1; bash lab/make_windows4.sh change4 2; echo "pieces of the voice-changer copies ready $(date +%H:%M:%S)"
bash lab/train4.sh 1; echo "round 1 done $(date +%H:%M:%S)"
