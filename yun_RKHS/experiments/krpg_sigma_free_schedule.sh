#!/usr/bin/env bash
# Start the σ²-free comparison when the low-resolution study has finished (never two heavy jobs at once).
cd "$(dirname "$0")/.."
until grep -q "ALL DONE" output/krpg_study_lowres/progress.txt 2>/dev/null; do sleep 10; done
mkdir -p output/krpg_sigma_free
SF_DEADLINE=18:45 julia --project=. -t 8 experiments/krpg_sigma_free.jl > output/krpg_sigma_free/run.log 2>&1
