#!/usr/bin/env bash
# The 6-hour plan of 9 Dec 2026 (bd blkMgc-ga2), run once, detached. Study started 14:06, so everything ends by ~20:05.
#  1. the full-resolution run (8192 rays, Julia PID given as $1, started 14:06) is stopped right after the chest_bench ultra_low_s30 sample;
#  2. low resolution, all 9 images x 4 levels x 3 noise draws: 32 angles x 64 detectors = 2048 rays (output/krpg_study_lowres);
#  3. full resolution again, one draw, the two mixed-noise levels for every image, no new sample after 19:48 (output/krpg_study).
cd "$(dirname "$0")/.."
OUT=output/krpg_study
until grep -q "^chest_bench,ultra_low_s30,.*,KR-PG," $OUT/results.csv; do sleep 15; done
taskkill //PID "$1" //F; sleep 5
echo "$(date +%H:%M:%S)  stopped for the low-resolution run (scheduler)" >> $OUT/progress.txt
mkdir -p output/krpg_study_lowres
KRPG_OUT=krpg_study_lowres KRPG_M=64 KRPG_NA=32 KRPG_SEEDS=1:3 KRPG_DEADLINE=17:00 \
  julia --project=. -t 8 experiments/krpg_study.jl > output/krpg_study_lowres/run.log 2>&1
KRPG_LEVELS=lodopab_s30,ultra_low_s30 KRPG_SEEDS=1 KRPG_DEADLINE=19:48 \
  julia --project=. -t 8 experiments/krpg_study.jl >> $OUT/run.log 2>&1
echo "$(date +%H:%M:%S)  schedule finished" >> $OUT/progress.txt
