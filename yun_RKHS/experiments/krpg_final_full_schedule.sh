#!/bin/bash
# After the fair chain ends: merge, then more full-resolution samples (fair KR-PG) appended to output/krpg_final_full.
cd "$(dirname "$0")/.."; LOG=output/krpg_final_full_schedule.log
until grep -q "schedule finished" output/krpg_fair_schedule.log; do sleep 30; done
while tasklist //FI "IMAGENAME eq julia.exe" | grep -q julia; do sleep 20; done
echo "$(date +%T) merge" >> $LOG; python experiments/krpg_fair_merge.py >> $LOG 2>&1
echo "$(date +%T) start full-res fair study" >> $LOG
KRPG_OUT=krpg_final_full KRPG_LEVELS=lodopab_s30,ultra_low_s30 KRPG_IMAGES=head_ct,abdomen_lodopab_100,shepp_logan,apple_31101_214 KRPG_DEADLINE=21:50 \
  julia --project=. -t 8 experiments/krpg_study_fair.jl >> output/krpg_final_full_run.log 2>&1
echo "$(date +%T) schedule finished" >> $LOG
