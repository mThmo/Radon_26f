# Poisson–Gaussian extension of Yun & Panaretos' kernel reconstruction

Yun's original code (`src/KernelTomoRecons.jl`, `src/PhantomImage.jl`, `main_tomo_recons.jl`, `README.md`) is untouched.
Everything below was added on top of it.

## What it does

Yun & Panaretos' kernel reconstruction (KR) assumes Gaussian noise on the sinogram and solves one linear system
`(W + νI) α = Y`. Here the sinogram comes from photon counts, `N ~ Poisson(I0 e^{-p})`, with extra constant-variance
noise `σ²` on the line integral. The estimator minimizes a penalized likelihood

    J(α) = Σ [ N p + (N + 1/σ²) log(1 + σ² I0 e^{-p}) ] + ω αᵀWα,   p = Wα,

the negative-binomial loss with mean `λ = I0 e^{-p}` and variance `λ + σ²λ²` (the Poisson loss when σ = 0).
It is solved by Fisher scoring: `(W + 2ω diag(1/λ + σ²)) α_new = p + 1 - N/λ`.
The kernel width γ and the penalty ω are chosen by cross-validation that holds out whole projections.

**Adaptive KR (KR-Res).** After a first fit on a coarse scan, the fit predicts every unmeasured ray for free (`W[T,S] α`).
Rays whose measured counts disagree significantly with that prediction (negative-binomial Pearson residuals, smoothed along the
detector) are added, and the fit is updated incrementally. No regions are hand-picked.

## Layout

**Library (`src/`)**

| File | Contents |
|---|---|
| `PoissonKR.jl` | Reference solver (`poisson_coefs`, `poisson_recons`), one-step weighted solve (`pwls_*`), CV (`cv_angle_pg`, `cv_angle_gaussian`) |
| `IncrementalKR.jl` | **Fast solver used by new experiments**: bordered PWLS Cholesky + PCG Fisher scoring (`KRState`, `extend!`, `fit!`, `predict_unmeasured` with posterior variance), fast CV (`cv_pg`, `cv_gauss`) and adaptive γ/penalty search (`search_log2`, `tune_pg`, `tune_gauss`) |
| `NoiseGen.jl` | `noisy_sinogram(sino; I0, σ, p_max)`: Poisson counts plus log-domain Gaussian noise |
| `DoseGrid.jl` + `../config/dose_grid.toml` | **Data-level parameters**: realistic doses, p_max per phantom, Gaussian share → σ, run lists. Primer: `../writeup/primers/dose_levels.md` |
| `KRRays.jl`, `KRRender.jl` | Gram matrices for arbitrary ray sets, rendering, analytic Shepp–Logan projections |
| `hvs_metrics.py` | **Image metrics used project-wide**: PSNR, PSNR-HVS, UQI, UQI-HVS (Egiazarian et al.) and relative error |
| `fbp_windows.py`, `fbp_advanced.py`, `fbp_oracle.py` | Windowed FBP, data-driven Wiener window, **oracle Wiener FBP** (true spectrum and noise: an upper bound for FBP) |

**Experiments (`experiments/`; output in `output/<name>/`)**

| Script | Purpose | Status |
|---|---|---|
| `akr_benchmark.jl` | **Current main benchmark**: FBP-oracle vs Yun KR vs KR-Poisson vs KR-PG vs adaptive KR over the dose grid | current |
| `akr_figures.jl` | Figures + `summary.md` from `akr_benchmark` results | current |
| `dose_grid_report.jl` | What each dose-grid level looks like (photon counts, Gaussian share, sinograms) | current |
| `profile_cv.jl` | Timing of the CV building blocks | tool |
| `kr_roi_residual.jl`, `kr_roi.jl` | First adaptive-ray studies (residual vs variance vs random rules) | superseded by akr_benchmark |
| `phantom_study.jl`, `_hires`, `_wide` | First KR vs FBP comparisons (64–128 px, old noise levels) | results in the paper §6 |
| `kr_highres.jl`, `kr_highres_fbpcheck.jl` | 256 px renders and FBP fairness check | done |
| `compare_pg.jl`, `sweep_noise.jl`, `tune_gamma.jl`, `fbp_study.jl`, `limited_angle.jl` | Early exploratory studies | archive |

**Other:** `test/test_poissonkr.jl` and `test/test_incremental_kr.jl` (correctness checks), `writeups/` (derivation, results
summary, limited-angle note), `medicalData/` (chest-CT PNG slices used as phantoms).

## Running

From `yun_RKHS/` (Julia project here; Python with numpy, scipy, scikit-image and Pillow via PyCall):

```
julia --project=. test/test_incremental_kr.jl                 # ~1 min (default small size)
julia --project=. experiments/dose_grid_report.jl             # ~1 min
KR_AKR_SMOKE=1 julia --project=. -t 8 experiments/akr_benchmark.jl chest_ultra_low_s30   # ~1 min smoke test
julia --project=. -t 8 experiments/akr_benchmark.jl [filter]  # hours; edit config/dose_grid.toml [benchmark] first
julia --project=. experiments/akr_figures.jl                  # figures from the finished configs
```

## Conventions

- Penalty `ω‖f‖²` (not τ/2); `σ` in rescaled line-integral units (max line integral = `p_max`); reconstructions from
  `noisy_sinogram` data are divided by `ns.scale` to return to phantom units.
- Noise levels are named `<dose>_s<100·share>` (e.g. `lodopab_s30`); see the dose primer for why noise is set by dose × Gaussian share.
- Report image quality with `hvs_metrics.metrics(truth, rec, disc)` (PSNR-HVS, UQI-HVS, relative error), never MSE alone.
- Every experiment writes a `progress.txt` log and a results CSV into its own `output/<name>/` folder.
