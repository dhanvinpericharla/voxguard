#!/bin/bash
# Both processors cut and store the practice pieces of version 4, in several parts, so that nothing is lost if the computer stops. Finished parts are skipped.
# usage: PY=python3 make_windows4.sh set parts      for example: val4 2, new4 6, change4 2
# The MALLOC settings keep used memory instead of giving it back after every piece, which saves time.
cd /voxguard/lab; export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_MMAP_THRESHOLD_=1073741824 MALLOC_TRIM_THRESHOLD_=1610612736 MALLOC_TOP_PAD_=67108864; PY=${PY:-python3}; s=$1; n=$2
for k in $(seq 0 $((n - 1))); do
  [ -f ../raw/v3/win/${s}_$k.json ] && continue
  while [ $(jobs -rp | wc -l) -ge 2 ]; do wait -n; done
  $PY windows4.py $k $n ../raw/v3/win/$s $s > /tmp/w4_$s$k.log 2>&1 &
done; wait; tail -qn1 /tmp/w4_$s*.log
