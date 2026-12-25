#!/bin/bash
# Bring every finished AI clip through the word check, the phone copies and the measurement. Safe to run again at any time.
cd /voxguard; tag=$(date +%H%M%S)
python code/step2_build_versions.py 0 1 only_ai > logs/versions_ai_$tag.log 2>&1
python - "$tag" <<'PY'
import sys, glob, os, pandas as pd
T = "/voxguard/tables"; done = set()
for f in glob.glob(f"{T}/_asr_ai_*.csv"): done |= set(pd.read_csv(f).clip_id)
n = [p for p in sorted(glob.glob("/voxguard/audio/ai_raw/*.wav")) if os.path.basename(p)[:-4] not in done and os.path.exists(f"/voxguard/audio/phone_real/{os.path.basename(p)}")]
pd.DataFrame(dict(clip_id=[os.path.basename(p)[:-4] for p in n], path=n)).to_csv(f"{T}/_todo_{sys.argv[1]}.csv", index=False); print(len(n), "clips to check")
PY
python code/vg_asr.py tables/_todo_$tag.csv tables/_asr_ai_$tag.csv 0 1 > logs/asr_ai_$tag.log 2>&1; tail -n 1 logs/asr_ai_$tag.log; rm -f tables/_todo_$tag.csv
python code/step3_measure.py ${1:-0} ${2:-1} only_ai > logs/measure_ai_$tag.log 2>&1; tail -n 1 logs/measure_ai_$tag.log
