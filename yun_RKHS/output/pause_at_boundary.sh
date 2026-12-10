#!/usr/bin/env bash
# Stop the low-res study right after the sample in progress is written to results.csv.
cd "$(dirname "$0")/krpg_study_lowres"
n0=$(wc -l < results.csv)
until [ "$(wc -l < results.csv)" -gt "$n0" ]; do sleep 5; done
sleep 3
taskkill //PID 1836 //F; taskkill //PID 13728 //F
echo "$(date +%H:%M:%S)  paused by user request (sigma^2 must not be given to KR-PG); resume later with the same command" >> progress.txt
