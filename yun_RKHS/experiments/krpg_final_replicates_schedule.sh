#!/bin/bash
# Final run (9 Dec): after the full-res study ends by itself, run noise draws 2 and 3 for chest_bench and shepp_logan at
# lodopab_s30 (fair KR-PG, full resolution, all three methods). Appended to output/krpg_final_full. Nothing is stopped.
cd "$(dirname "$0")/.."; LOG=output/krpg_final_replicates_schedule.log
until grep -q "schedule finished" output/krpg_final_full_schedule.log; do sleep 15; done
echo "$(date +%T) start replicates" >> $LOG
KRPG_OUT=krpg_final_full KRPG_LEVELS=lodopab_s30 KRPG_IMAGES=chest_bench,shepp_logan KRPG_SEEDS=1:3 KRPG_DEADLINE=22:45 \
  julia --project=. -t 8 experiments/krpg_study_fair.jl >> output/krpg_final_replicates_run.log 2>&1
echo "$(date +%T) schedule finished" >> $LOG
