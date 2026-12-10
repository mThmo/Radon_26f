#!/usr/bin/env bash
# Rebuild the paper when the low-resolution run finishes, and again when the whole schedule (full resolution) finishes.
# Light work (Python + LaTeX); safe to run alongside the study. Log: rebuild.log.
cd "$(dirname "$0")"
OUT=../../yun_RKHS/output
rebuild() {
  echo "$(date +%H:%M:%S)  rebuilding ($1)" >> rebuild.log
  python make_paper_results.py >> rebuild.log 2>&1
  latexmk -pdf -interaction=nonstopmode draft.tex > build.log 2>&1
  grep "Output written" draft.log >> rebuild.log
}
until grep -q "ALL DONE" $OUT/krpg_study_lowres/progress.txt 2>/dev/null; do sleep 60; done
rebuild "low-resolution run finished"
until grep -q "schedule finished" $OUT/krpg_study/progress.txt 2>/dev/null; do sleep 60; done
rebuild "schedule finished"
