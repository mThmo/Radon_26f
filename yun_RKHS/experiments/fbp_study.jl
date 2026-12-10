### FBP window study under Poisson-Gaussian noise (extends compare_pg.jl's FBP side) ###
# Run from yun_RKHS:  julia --project=. experiments/fbp_study.jl     Writes output/fbp_study/*.png and prints a table.
# For each I0: RMSE of FBP over (window × cutoff) incl. the new blackman/parzen/lanczos and the data-driven
# Wiener window (no ground truth needed, no parameters),
# plus KR-PG (ω,σ² by hold-out-angle CV) for reference.

using LinearAlgebra, Random, Statistics, Printf
using CairoMakie
using PyCall
py"""
import numpy as np
from skimage.transform import radon
"""
const SRC = joinpath(dirname(@__DIR__), "src")
const OUT = joinpath(dirname(@__DIR__), "output", "fbp_study"); mkpath(OUT)
sys = pyimport("sys"); pushfirst!(PyVector(sys."path"), SRC)
fa = pyimport("fbp_advanced")
include(joinpath(SRC, "KernelTomoRecons.jl")); include(joinpath(SRC, "PhantomImage.jl"))
include(joinpath(SRC, "PoissonKR.jl"));         include(joinpath(SRC, "NoiseGen.jl"))
using .KernelTomoRecons, .MyPhantomTestImg, .PoissonKR, .NoiseGen

M = 64; N = 32; γ = 2^10; σ_true = 0.05; p_max = 5.0; h = div(M, 2)
I0s = [100.0, 300.0, 1000.0, 3000.0]
windows = ["hann", "hamming", "cosine", "shepp-logan", "blackman", "parzen", "lanczos"]
cutoffs = [0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]
ωs = 2.0 .^ (-10:2:0); σ2s = [0.0, 1e-3, 1e-2, 1e-1]

img = 10 .* MyPhantomTestImg.shepp_logan(M)
Random.seed!(123); ang = sort(rand(N)); ang_deg = 180.0 .* ang; ang_rad = pi .* ang
sino = py"radon"(img, ang_deg) ./ h
rmse(rec) = sqrt(sum((img .- rec) .^ 2) / (M^2 * π / 4))
W = thrd_gweight(M, ang_rad, γ); back = thrd_gbckproj(M, ang_rad, γ)

best = Dict{Float64,Any}(); heat = Dict{Float64,Matrix{Float64}}()
for I0 in I0s
    ns = noisy_sinogram(sino; I0=I0, σ=σ_true, p_max=p_max, rng=MersenneTwister(1 + round(Int, I0)))
    pix = (ns.y ./ ns.scale) .* h
    f(w, c) = rmse(fa.advanced_fbp(pix, ang_deg; window=w, cutoff=c, angle_weights=true))
    H = [f(w, c) for w in windows, c in cutoffs]; heat[I0] = H
    i, j = Tuple(argmin(H))
    ramp = f("ramp", 1.0); wien = f("wiener", 1.0)
    cv = cv_angle_pg(W, ns.pseudo, I0, ωs, σ2s; K=3); a, b = Tuple(argmin(cv))
    kr = rmse(poisson_recons(ns.pseudo, I0, back, W, ωs[a]; σ2=σ2s[b]) ./ ns.scale)
    best[I0] = (ramp=ramp, wiener=wien, best=H[i, j], params=(windows[i], cutoffs[j]), kr=kr)
end

@printf("\nFBP study (M=%d, N=%d, σ=%.3g).  RMSE vs ground truth\n", M, N, σ_true)
@printf("%8s | %8s %8s | %-32s | %8s\n", "I0", "ramp", "wiener", "best window (oracle)", "KR-PG")
for I0 in I0s
    r = best[I0]
    @printf("%8g | %8.3f %8.3f | %-32s | %8.3f\n", I0, r.ramp, r.wiener,
            "$(r.params[1]) c=$(r.params[2]): $(round(r.best; digits=3))", r.kr)
end

fig = Figure(size=(1500, 400), fontsize=18)
for (k, I0) in enumerate(I0s)
    ax = Axis(fig[1, k], title="I0=$(Int(I0)): RMSE", xlabel="cutoff", xticks=(1:length(cutoffs), string.(cutoffs)),
              yticks=(1:length(windows), windows))
    hm = heatmap!(ax, 1:length(cutoffs), 1:length(windows), heat[I0]'; colormap=:viridis)
    Colorbar(fig[2, k], hm; vertical=false)
end
save(joinpath(OUT, "fbp_study_heatmaps.png"), fig)
f2 = Figure(size=(900, 600), fontsize=20)
ax2 = Axis(f2[1, 1], xscale=log10, xlabel="I0", ylabel="RMSE", title="FBP variants vs KR-PG")
for (nm, k) in (("ramp", :ramp), ("wiener", :wiener), ("best window", :best), ("KR-PG", :kr))
    scatterlines!(ax2, I0s, [getproperty(best[I], k) for I in I0s], label=nm)
end
axislegend(ax2; position=:rt); save(joinpath(OUT, "fbp_study_vs_I0.png"), f2)
@info "figures written to $OUT"
