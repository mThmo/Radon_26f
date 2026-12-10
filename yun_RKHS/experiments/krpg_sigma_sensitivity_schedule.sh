#!/usr/bin/env bash
# Start the σ² sensitivity check once the study schedule has finished (never two heavy jobs at once).
cd "$(dirname "$0")/.."
until grep -q "schedule finished" output/krpg_study/progress.txt 2>/dev/null; do sleep 60; done
sleep 120   # let the paper rebuild (light) finish first
mkdir -p output/krpg_sigma_sensitivity
julia --project=. -t 8 experiments/krpg_sigma_sensitivity.jl > output/krpg_sigma_sensitivity/run.log 2>&1
