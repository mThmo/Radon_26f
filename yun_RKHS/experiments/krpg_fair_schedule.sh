#!/usr/bin/env bash
# Final fair-KR-PG runs, strictly one after another (4 cores). Log: output/krpg_fair_schedule.log
cd "$(dirname "$0")/.."
log() { echo "$(date +%H:%M:%S)  $1" >> output/krpg_fair_schedule.log; }
# 0. let the method test finish its second image (head_ct), then stop it
until grep -q "head_ct_ultra_low_s30_seed1\] staged" output/krpg_sigma_free/progress.txt || grep -q "ALL DONE" output/krpg_sigma_free/progress.txt; do sleep 10; done
powershell -NoProfile -Command "Get-CimInstance Win32_Process | Where-Object { \$_.CommandLine -like '*krpg_sigma_free.jl*' -and \$_.Name -like 'julia*' } | ForEach-Object { taskkill /PID \$_.ProcessId /T /F }" >> output/krpg_fair_schedule.log 2>&1
sleep 5; log "method test stopped after 2 images"
run() { log "start $1"; mkdir -p output/$1; env "${@:2}" SF_OUT=$1 julia --project=. -t 8 experiments/krpg_fair.jl >> output/$1/run.log 2>&1; log "end $1"; }
# 1. headline: sinogram-estimated σ², all saved low-res samples (9 images × 4 levels × 3 draws)
run krpg_fair_lowres SF_VARIANTS=sinogram SF_SEEDS=1:3
# 2. the saved full-resolution samples
run krpg_fair_full SF_RUN=krpg_study SF_VARIANTS=sinogram SF_IMAGES=chest_bench
# 3. comparison of σ² choices: KR-residual estimate and σ²=0 on 5 images, first draw
run krpg_sigma_free2 SF_VARIANTS=kr_res,poisson SF_SEEDS=1 SF_IMAGES=chest_bench,head_ct,abdomen_lodopab_100,shepp_logan,apple_31101_214
log "schedule finished"
