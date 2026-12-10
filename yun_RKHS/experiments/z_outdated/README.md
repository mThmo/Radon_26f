# Outdated / parked experiments (moved here 9 Dec 2026)
Not part of the paper's results. Kept for the record; their outputs are in `../../output/outdated/`.
- Staged KR and the PWLS surrogate for tuning (`staged_kr`, `staged_figures`, `surrogate_check`): parked, not used (bd dc6.6.2).
- Kernel-width experiments (`blend_widths`, `sum_kernel`, `gamma_choice`): parked; the paper uses the cap gamma <= 1/(2 Delta^2).
- KR-Residual / region of interest (`kr_roi`, `kr_roi_residual`) and high-resolution runs (`kr_highres*`): not in the paper.
- Early studies superseded by `akr_benchmark.jl` and `krpg_study.jl`: `phantom_study_hires`, `phantom_study_wide`,
  `compare_pg`, `sweep_noise`, `tune_gamma`, `profile_cv`, `limited_angle`.
To rerun one, move it back to `experiments/` first: the scripts locate `src/` and `output/` relative to their own folder.
