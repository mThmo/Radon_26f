### Does tuning the kernel width γ matter? (cursory) ###
# Run from yun_RKHS:  julia --project=. experiments/tune_gamma.jl     (~10-15 min). Writes output/tune_gamma/tune_gamma.csv/.png
# For 3 phantoms (Shepp-Logan, one random-ellipse, one chest-CT PNG) at I0=100, σ=0.1 (M=64, N=32):
# for each γ ∈ 2^8..2^12 compute the hold-out-angle CV score (min over ω,σ²), and the RMSE of the KR-PG fit at that
# CV-chosen (ω,σ²). Compares "CV-chosen γ" with "best γ by true RMSE (oracle)" and the fixed default γ = 2^10.

using LinearAlgebra, Random, Statistics, Printf
using CairoMakie
using PyCall
py"""
import numpy as np
from skimage.transform import radon
from PIL import Image
import glob
def load(path, M):
    im = Image.open(path).convert('L'); w, h = im.size; s = max(w, h)
    sq = Image.new('L', (s, s), 0); sq.paste(im, ((s - w) // 2, (s - h) // 2))
    a = np.asarray(sq.resize((M, M), Image.BILINEAR), dtype=float) / 255.0
    y, x = np.mgrid[:M, :M]; r = np.hypot(x - (M - 1) / 2, y - (M - 1) / 2)
    a[r > M / 2 - 1] = 0.0
    return a
"""
const SRC = joinpath(dirname(@__DIR__), "src")
const OUT = joinpath(dirname(@__DIR__), "output", "tune_gamma"); mkpath(OUT)
include(joinpath(SRC, "KernelTomoRecons.jl")); include(joinpath(SRC, "PhantomImage.jl"))
include(joinpath(SRC, "PoissonKR.jl"));         include(joinpath(SRC, "NoiseGen.jl"))
using .KernelTomoRecons, .MyPhantomTestImg, .PoissonKR, .NoiseGen

M = 64; N = 32; h = div(M, 2); I0 = 100.0; σ = 0.1; p_max = 5.0; K = 3
γs = [2^8, 2^9, 2^10, 2^11, 2^12]
ωs = 2.0 .^ (-8:2:-2); σ2s = [0.0, 1e-2, 1e-1]
root = joinpath(dirname(SRC), "medicalData")
Random.seed!(1); circ = 10 .* max.(MyPhantomTestImg.random_circles(M; n_circles=12), 0.0)
png = first(sort(filter(f -> endswith(f, ".png"), readdir(joinpath(root, "Data/test/adenocarcinoma"); join=true))))
phantoms = ["shepp_logan" => 10 .* MyPhantomTestImg.shepp_logan(M), "circles1" => circ,
            "chest_adeno" => 10 .* Matrix{Float64}(py"load"(png, M))]
Random.seed!(123); ang = sort(rand(N)); ang_deg = 180.0 .* ang; ang_rad = pi .* ang

rows = []
for γ in γs
    @info "γ = 2^$(Int(log2(γ)))"
    W = thrd_gweight(M, ang_rad, γ); back = thrd_gbckproj(M, ang_rad, γ)
    for (name, img) in phantoms
        rms = sqrt(sum(img .^ 2) / (M^2 * π / 4)); rel(rec) = sqrt(sum((img .- rec) .^ 2) / (M^2 * π / 4)) / rms
        ns = noisy_sinogram(py"radon"(img, ang_deg) ./ h; I0=I0, σ=σ, p_max=p_max, rng=MersenneTwister(42)); s = ns.scale
        cv = try cv_angle_pg(W, ns.pseudo, I0, ωs, σ2s; K=K) catch e; fill(NaN, length(ωs), length(σ2s)) end
        any(isfinite, cv) || (push!(rows, (phantom=name, γ=γ, cv=NaN, rmse=NaN, rmse_oracle=NaN)); continue)
        a, b = Tuple(argmin(replace(cv, NaN => Inf)))
        rp(ω, σ2) = rel(poisson_recons(ns.pseudo, I0, back, W, ω; σ2=σ2) ./ s)
        orc = minimum(rp(ω, σ2) for ω in ωs, σ2 in σ2s)
        push!(rows, (phantom=name, γ=γ, cv=cv[a, b], rmse=rp(ωs[a], σ2s[b]), rmse_oracle=orc))
        @printf("  %-12s γ=2^%-2d  CV %.4f   rel.RMSE(CV-chosen ω,σ²) %.3f   oracle %.3f\n", name, log2(γ), cv[a, b], rows[end].rmse, orc)
    end
end
open(joinpath(OUT, "tune_gamma.csv"), "w") do io
    println(io, "phantom,gamma,cv,rmse,rmse_oracle"); for r in rows; println(io, join(values(r), ",")); end
end
println("\nper phantom: γ chosen by CV vs γ best by RMSE vs fixed 2^10")
for (name, _) in phantoms
    r = filter(x -> x.phantom == name && isfinite(x.cv), rows)
    c = r[argmin(getfield.(r, :cv))]; o = r[argmin(getfield.(r, :rmse))]; f = first(filter(x -> x.γ == 2^10, r))
    @printf("%-12s CV picks γ=2^%d (RMSE %.3f) | best RMSE γ=2^%d (%.3f) | fixed 2^10 (%.3f)\n", name, log2(c.γ), c.rmse, log2(o.γ), o.rmse, f.rmse)
end
fig = Figure(size=(1000, 450), fontsize=18)
ax = Axis(fig[1, 1], xlabel="log₂ γ", ylabel="relative RMSE (CV-chosen ω,σ²)", title="KR-PG vs kernel width, I0=$(Int(I0)), σ=$σ")
for (name, _) in phantoms
    r = filter(x -> x.phantom == name && isfinite(x.rmse), rows); scatterlines!(ax, log2.(getfield.(r, :γ)), getfield.(r, :rmse), label=name)
end
axislegend(ax); save(joinpath(OUT, "tune_gamma.png"), fig)
@info "done"
