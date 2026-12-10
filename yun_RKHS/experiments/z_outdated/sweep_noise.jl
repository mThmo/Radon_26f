### Noise-regime sweep: where do KR-PG, KR-Poisson, KR-Gauss(log) and FBP differ most? ###
# Run from yun_RKHS:  julia --project=. experiments/sweep_noise.jl [grid|dense]
#   grid  : I0 ∈ {30,100,300} × σ ∈ {0.02,0.1,0.3}, N=32 angles   (~6 min)
#   dense : ultra-low-dose, many projections: N=64, I0 ∈ {30,100}, σ=0.1       (~15 min)
# Per-ray variance is e^p/I0 + σ²: the Poisson part exceeds the Gaussian part on rays with p > log(I0σ²) and
# is below it elsewhere, so both terms matter within one sinogram whenever I0·σ² is of order 1..e^p_max.
# Prints RMSE (CV-chosen parameters, no ground truth) and "oracle on grid"; writes output/sweep_noise/sweep_<mode>.csv/.png

using LinearAlgebra, Random, Statistics, Printf
using CairoMakie
using PyCall
py"""
import numpy as np
from skimage.transform import radon
"""
const SRC = joinpath(dirname(@__DIR__), "src")
const OUT = joinpath(dirname(@__DIR__), "output", "sweep_noise"); mkpath(OUT)
sys = pyimport("sys"); pushfirst!(PyVector(sys."path"), SRC)
fa = pyimport("fbp_advanced")
include(joinpath(SRC, "KernelTomoRecons.jl")); include(joinpath(SRC, "PhantomImage.jl"))
include(joinpath(SRC, "PoissonKR.jl"));         include(joinpath(SRC, "NoiseGen.jl"))
using .KernelTomoRecons, .MyPhantomTestImg, .PoissonKR, .NoiseGen

mode = isempty(ARGS) ? "grid" : ARGS[1]
M = 64; h = div(M, 2); γ = 2^10; p_max = 5.0
cells, N, ωs, σ2s, K = mode == "dense" ?
    ([(30.0, 0.1), (100.0, 0.1)], 64, 2.0 .^ (-8:2:-2), [0.0, 1e-2, 1e-1, 1.0], 3) :
    ([(I0, σ) for σ in (0.02, 0.1, 0.3) for I0 in (30.0, 100.0, 300.0)], 32, 2.0 .^ (-8:2:0),
     [0.0, 1e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0], 3)
νs = 2.0 .^ (-14:2:0)

img = 10 .* MyPhantomTestImg.shepp_logan(M)
Random.seed!(123); ang = sort(rand(N)); ang_deg = 180.0 .* ang; ang_rad = pi .* ang
sino = py"radon"(img, ang_deg) ./ h
rmse(rec) = sqrt(sum((img .- rec) .^ 2) / (M^2 * π / 4))
@info "Gram matrix M=$M N=$N"; W = thrd_gweight(M, ang_rad, γ); back = thrd_gbckproj(M, ang_rad, γ)
fbp_grid = vcat([("hann", c) for c in (0.3, 0.5, 0.7, 1.0)], [("hamming", c) for c in (0.5, 1.0)], [("shepp-logan", 1.0)])

rows = []
for (I0, σ) in cells
    ns = noisy_sinogram(sino; I0=I0, σ=σ, p_max=p_max, rng=MersenneTwister(7 + round(Int, 10I0 + 1000σ)))
    s = ns.scale; pix = (ns.y ./ s) .* h
    f(w, c) = rmse(fa.advanced_fbp(pix, ang_deg; window=w, cutoff=c, angle_weights=true))
    ramp = f("ramp", 1.0); wien = f("wiener", 1.0); fbest = minimum(f(w, c) for (w, c) in fbp_grid)
    cvg = cv_angle_gaussian(W, vec(ns.y), M, νs; K=K)
    rg(ν) = rmse(gker_recons(ns.y, back, W, ν) ./ s)
    g = rg(νs[argmin(cvg)]); g_or = minimum(rg(ν) for ν in νs)
    cv = cv_angle_pg(W, ns.pseudo, I0, ωs, σ2s; K=K)
    rp(ω, σ2) = rmse(poisson_recons(ns.pseudo, I0, back, W, ω; σ2=σ2) ./ s)
    a, b = Tuple(argmin(cv)); pg = rp(ωs[a], σ2s[b]); a0 = argmin(cv[:, 1]); po = rp(ωs[a0], 0.0)
    pg_or = minimum(rp(ω, σ2) for ω in ωs, σ2 in σ2s); po_or = minimum(rp(ω, 0.0) for ω in ωs)
    push!(rows, (I0=I0, σ=σ, ramp=ramp, wiener=wien, fbp=fbest, g=g, g_or=g_or, po=po, po_or=po_or, pg=pg, pg_or=pg_or, σ2=σ2s[b]))
    @printf("I0=%5g σ=%.2f | FBP ramp %.2f wien %.2f best %.2f | Gauss %.2f (or %.2f) | Poisson %.2f (or %.2f) | PG %.2f (or %.2f) σ²cv=%g\n",
            I0, σ, ramp, wien, fbest, g, g_or, po, po_or, pg, pg_or, σ2s[b])
end
open(joinpath(OUT, "sweep_$mode.csv"), "w") do io
    println(io, join(string.(keys(rows[1])), ","))
    for r in rows; println(io, join(string.(values(r)), ",")); end
end
if mode == "grid"
    Is = [30.0, 100.0, 300.0]; Ss = [0.02, 0.1, 0.3]
    get(k, f) = [getproperty(first(filter(r -> r.I0 == I && r.σ == S, rows)), f) for S in Ss, I in Is]
    fig = Figure(size=(1500, 450), fontsize=18)
    for (k, (ttl, A)) in enumerate((("FBP best − KR-PG (RMSE)", get(0, :fbp) .- get(0, :pg)),
                                    ("KR-Poisson − KR-PG", get(0, :po) .- get(0, :pg)),
                                    ("KR-Gauss(log) − KR-PG", get(0, :g) .- get(0, :pg))))
        ax = Axis(fig[1, k], title=ttl, xlabel="I0", ylabel="σ", xticks=(1:3, string.(Int.(Is))), yticks=(1:3, string.(Ss)))
        hm = heatmap!(ax, 1:3, 1:3, A'; colormap=:balance, colorrange=(-maximum(abs.(A)), maximum(abs.(A))))
        Colorbar(fig[1, k][1, 2], hm)
    end
    save(joinpath(OUT, "sweep_grid.png"), fig)
end
@info "done"
