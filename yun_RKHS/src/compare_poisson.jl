### Poisson-noise comparison: windowed FBP vs kernel reconstruction (KR) ###
# Run from the repo root (next to main_tomo_recons.jl). Needs src/KernelTomoRecons.jl,
# src/PhantomImage.jl, src/PoissonKR.jl and src/fbp_windows.py.
#
# Methods (all see the SAME Poisson photon counts N ~ Poisson(I0 e^{-p})):
#   FBP window     : windowed FBP on p̂ = -log(max(N,1)/I0); window/cutoff/σ tuned
#   KR-Gauss(log)  : Yun & Panaretos' KR (squared loss, one ν) applied to p̂
#   KR-PWLS        : KR with per-ray weights v = 1/N          (one Cholesky)
#   KR-Poisson     : KR with the exact Poisson likelihood     (Newton, a few Cholesky)
# Protocol: every method's parameters are chosen by mean RMSE on `tune_seeds`
# (oracle tuning: uses the ground-truth phantom, equally generous to every method) and the
# reported RMSE is the mean over *different* noise draws, `test_seeds`.

using LinearAlgebra, Random, Statistics, Printf
using PyCall
py"""
import numpy as np
from skimage.transform import radon
"""
sys = pyimport("sys"); pushfirst!(PyVector(sys."path"), "src")
fw = pyimport("fbp_windows")

include("src/KernelTomoRecons.jl")
include("src/PhantomImage.jl")
include("src/PoissonKR.jl")
using .KernelTomoRecons
using .PoissonKR            # (phantoms are called as MyPhantomTestImg.shepp_logan to avoid name clashes)

## ---------------------------------------------------------------- configuration
M::Int64 = 100                      # mesh points (use 100 for tuning grids; 200 is ~8x slower)
N::Int64 = 40                       # angles
equiangular = false                 # false = random angles (λ = 0 in the paper)
I0s = [100.0, 300.0, 1000.0]        # photons per ray. NB: p_max ≈ 5, so the worst rays see I0·e^-5 photons.
γs = [2^9, 2^10, 2^11]              # Gaussian-kernel parameter (Int64 required by KernelTomoRecons)
νs = 2.0 .^ (-14:2:-2)              # ridge parameter for KR-Gauss(log)
τs = 2.0 .^ (-8:2:2)                # penalty for KR-PWLS / KR-Poisson (ν_eff ≈ τ/λ per ray)
tune_seeds = 1:2
test_seeds = 3:5
do_cv = true                        # demo of LOO / GCV / Morozov / hold-out-angle CV for ν
h = div(M, 2)

img = 10 .* MyPhantomTestImg.shepp_logan(M)
if equiangular
    ang_deg = collect(range(start=0.0, step=180.0 / N, length=N))
    ang_rad = collect(range(start=0.0, step=pi / N, length=N))
else
    Random.seed!(123); ang = sort(rand(N)); ang_deg = 180.0 .* ang; ang_rad = pi .* ang
end

sino_scaled = py"radon"(img, ang_deg) ./ h          # unit-ball units, as in main_tomo_recons.jl
@printf("max line integral p = %.2f  (photons on worst ray at I0=100: %.2f)\n", maximum(sino_scaled), 100 * exp(-maximum(sino_scaled)))

rmse(rec) = sqrt(sum((img .- rec) .^ 2) / (M^2 * π / 4))     # same normalization as the paper/main script

allseeds = vcat(collect(tune_seeds), collect(test_seeds))
counts = Dict((I0, s) => poisson_sinogram(sino_scaled, I0; rng=MersenneTwister(10_000 * round(Int, I0) + s))
              for I0 in I0s for s in allseeds)

scores = Dict{Tuple{Float64,String,Any},Dict{Int,Float64}}()
record!(I0, method, params, s, val) = (get!(scores, (I0, method, params), Dict{Int,Float64}())[s] = val)

## ---------------------------------------------------------------- windowed FBP
fbp_grid = vcat([("ramp", 1.0, 1.0)],
                [(w, c, 1.0) for w in ("hann", "hamming", "cosine", "shepp-logan") for c in (0.3, 0.4, 0.5, 0.6, 0.8, 1.0)],
                [("gaussian", 1.0, s) for s in (0.5, 0.75, 1.0, 1.5, 2.0, 3.0)])

for I0 in I0s, s in allseeds
    phat_pix = line_integrals(counts[(I0, s)], I0) .* h      # back to pixel units for the skimage-style FBP
    for (w, c, sg) in fbp_grid
        rec = fw.windowed_fbp(phat_pix, ang_deg; window=w, cutoff=c, sigma=sg, angle_weights=!equiangular)
        record!(I0, "FBP", (w, c, sg), s, rmse(rec))
    end
end

## ---------------------------------------------------------------- kernel reconstruction
for γ in γs
    @info "γ = $γ: building Gram matrix and backprojection"
    W = thrd_gweight(M, ang_rad, γ)
    back = thrd_gbckproj(M, ang_rad, γ)
    for I0 in I0s, s in allseeds
        cnt = counts[(I0, s)]
        phat = line_integrals(cnt, I0)
        for ν in νs
            record!(I0, "KR-Gauss(log)", (γ, ν), s, rmse(gker_recons(phat, back, W, ν)))
        end
        for τ in τs
            record!(I0, "KR-PWLS", (γ, τ), s, rmse(pwls_recons(cnt, I0, back, W, τ)))
            record!(I0, "KR-Poisson", (γ, τ), s, rmse(poisson_recons(cnt, I0, back, W, τ)))
        end
    end
    @info "γ = $γ done"
end

## ---------------------------------------------------------------- report
function summarize(I0, method)
    ks = [k for k in keys(scores) if k[1] == I0 && k[2] == method]
    tune(k) = mean(scores[k][s] for s in tune_seeds)
    kb = argmin(tune, ks)
    t = [scores[kb][s] for s in test_seeds]
    return kb[3], mean(t), std(t)
end

println("\nRMSE on held-out noise draws (mean ± sd over $(length(test_seeds)) seeds); parameters tuned on $(length(tune_seeds)) other seeds")
for I0 in I0s
    @printf("\nI0 = %g photons/ray   (%s angles, M=%d, N=%d)\n", I0, equiangular ? "equiangular" : "random", M, N)
    ramp = [scores[(I0, "FBP", ("ramp", 1.0, 1.0))][s] for s in test_seeds]
    @printf("  %-15s %.2f ± %.2f   (no window)\n", "FBP ramp", mean(ramp), std(ramp))
    for m in ("FBP", "KR-Gauss(log)", "KR-PWLS", "KR-Poisson")
        p, mu, sd = summarize(I0, m)
        @printf("  %-15s %.2f ± %.2f   best params %s\n", m == "FBP" ? "FBP tuned" : m, mu, sd, string(p))
    end
end

## ---------------------------------------------------------------- choosing ν without ground truth
if do_cv
    I0 = I0s[2]; s = first(test_seeds)
    γ = summarize(I0, "KR-Gauss(log)")[1][1]
    @info "CV demo at I0=$I0, γ=$γ"
    W = thrd_gweight(M, ang_rad, γ)
    λe, U = ridge_eigen(W)                                   # once; then every ν is cheap
    Y = vec(line_integrals(counts[(I0, s)], I0))
    sc = ridge_path_scores(λe, U, Y, νs)
    cva = cv_angle_gaussian(W, Y, M, νs; K=5)
    oracle = [scores[(I0, "KR-Gauss(log)", (γ, ν))][s] for ν in νs]
    println("\n log2(ν)   LOOCV      GCV     hold-out-angle    df     image RMSE (oracle)")
    for (a, ν) in enumerate(νs)
        @printf(" %6.0f  %9.4f %9.4f %12.4f %9.1f %10.3f\n", log2(ν), sc.loocv[a], sc.gcv[a], cva[a], sc.df[a], oracle[a])
    end
    @printf("\n argmin: LOOCV → 2^%.0f, GCV → 2^%.0f, hold-out-angle → 2^%.0f, oracle RMSE → 2^%.0f\n",
            log2(νs[argmin(sc.loocv)]), log2(νs[argmin(sc.gcv)]), log2(νs[argmin(cva)]), log2(νs[argmin(oracle)]))
end
