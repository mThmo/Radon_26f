### Accuracy of the raw-data σ² estimator (bd blkMgc-dc6.6.1; design: writeup/primers/staged_protocol.tex, step 0) ###
# Run from yun_RKHS:  julia --project=. experiments/sigma2_check.jl        Output: output/sigma2_check/results.csv
# Pilot scan as in the protocol: A0 = 32 golden-ratio angles, all P = 512 detector bins, both phantoms. For every dose of the
# [report] grid and Gaussian shares 0, 0.1, 0.3, 0.6, 0.9 (3 noise seeds each), estimate σ² from the raw data alone
# (StagedKR.estimate_sigma2) and compare the implied share at the median object ray with the true share. No reconstruction.

using Random, Statistics, Printf
using PyCall
py"""
import numpy as np
from PIL import Image
def load(path, M):
    im = Image.open(path).convert('L'); w, h = im.size; s = max(w, h)
    sq = Image.new('L', (s, s), 0); sq.paste(im, ((s - w) // 2, (s - h) // 2))
    a = np.asarray(sq.resize((M, M), Image.BILINEAR), dtype=float) / 255.0
    y, x = np.mgrid[:M, :M]; r = np.hypot(x - (M - 1) / 2, y - (M - 1) / 2)
    a[r > M / 2 - 1] = 0.0
    return a
"""
const ROOT = dirname(@__DIR__); const SRC = joinpath(ROOT, "src")
include(joinpath(SRC, "PhantomImage.jl")); include(joinpath(SRC, "NoiseGen.jl")); include(joinpath(SRC, "DoseGrid.jl"))
include(joinpath(SRC, "IncrementalKR.jl")); include(joinpath(SRC, "StagedKR.jl"))
using .MyPhantomTestImg, .NoiseGen, .DoseGrid, .IncrementalKR, .StagedKR
skt = pyimport("skimage.transform")

const Q = parse(Float64, get(ENV, "KR_S2_Q", "0.5")); const OS = parse(Int, get(ENV, "KR_S2_OS", "0"));   # OS > 0: aperture-averaged sinogram
 const P = 512; const A0 = 32; const SHARES = [0.0, 0.1, 0.3, 0.6, 0.9]; const SEEDS = 1:3
const GRID = load_grid(); const DOSES = GRID["report"]["doses"]
chest(cls) = first(sort(filter(f -> endswith(f, ".png"), readdir(joinpath(ROOT, "medicalData", "Data", "test", cls); join=true))))
const IMGFN = ["shepp_logan" => (M -> 10 .* MyPhantomTestImg.shepp_logan(M)), "chest" => (M -> 10 .* Matrix{Float64}(py"load"(chest("normal"), M)))]
const PHANTOMS = [n => f(P) for (n, f) in IMGFN]
out = joinpath(ROOT, "output", "sigma2_check"); mkpath(out)

θ = rad2deg.(golden_angles(A0))
rows = String["phantom,dose,I0,share,seed,sigma2,sigma2_hat,share_hat,slope,intercept,spread,triples"]
@printf("%-12s %-10s %5s | %-22s | %-22s | %s\n", "phantom", "dose", "s", "share-hat (3 seeds)", "slope", "weight spread")
for (pname, imgfn) in IMGFN
    clean = OS > 0 ? aperture_sinogram(imgfn, θ, P; os=OS, radon=skt.radon) : Matrix{Float64}(skt.radon(imgfn(P), θ)) ./ (P ÷ 2)
    d2c = (clean[1:end-2, :] .- 2 .* clean[2:end-1, :] .+ clean[3:end, :]) .^ 2 ./ 6
    println(pname, ": noise-free second-difference variance (median, rescaled) ", round(median(d2c[clean[2:end-1, :] .> 0.05maximum(clean)]) * (p_max_for(GRID, pname) / maximum(clean))^2; sigdigits=3))
    pmax = p_max_for(GRID, pname); pclean = clean .* (pmax / maximum(clean))
    for d in DOSES, s in SHARES
        I0 = float(GRID["doses"][d]); σ = DoseGrid.sigma_for_share(pclean, I0, s)
        λmed = DoseGrid.lambda_med(pclean, I0)
        sh, sl, sp = Float64[], Float64[], Float64[]
        for seed in SEEDS
            ns = noisy_sinogram(clean; I0=I0, σ=σ, p_max=pmax, rng=MersenneTwister(seed))
            Yd = -log.(max.(ns.pseudo, 1e-12) ./ I0)                 # what a scanner sees: log of the measured intensity
            est = estimate_sigma2(Yd, ns.pseudo; q=Q)
            ŝ = est.sigma2 / (1 / λmed + est.sigma2); ρ = weight_spread(ns.pseudo, est.sigma2)
            push!(sh, ŝ); push!(sl, est.slope); push!(sp, ρ)
            push!(rows, join([pname, d, I0, s, seed, σ^2, est.sigma2, ŝ, est.slope, est.intercept, ρ, est.n], ","))
        end
        @printf("%-12s %-10s %5.2f | %s | %s | %.0f\n", pname, d, s, join((@sprintf("%.3f", x) for x in sh), " "),
                join((@sprintf("%.2f", x) for x in sl), " "), median(sp))
    end
end
write(joinpath(out, "results_q$(Q)_os$(OS).csv"), join(rows, "\n") * "\n")
println("wrote ", joinpath(out, "results_q$(Q)_os$(OS).csv"))
