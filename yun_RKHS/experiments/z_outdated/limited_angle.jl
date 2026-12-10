### Limited-angle tomography, heuristic look: FBP vs KR under moderate Poisson-Gaussian noise ###
# Run from yun_RKHS:  julia --project=. experiments/limited_angle.jl      (~3 min). Writes output/limited_angle/limited_angle.png and prints RMSE.
# N random angles in [0, A], A ∈ {180°, 135°, 90°}. FBP uses non-wrapping trapezoid weights over the arc (scaled so
# a full arc reproduces the usual normalization). KR uses the Gaussian-kernel Gram matrix for the same angles, with
# (ω,σ²) / ν chosen by hold-out-angle CV. This is a quick heuristic, not a study.

using LinearAlgebra, Random, Statistics, Printf
using CairoMakie
using PyCall
py"""
import numpy as np
from skimage.transform import radon
"""
const SRC = joinpath(dirname(@__DIR__), "src")
const OUT = joinpath(dirname(@__DIR__), "output", "limited_angle"); mkpath(OUT)
sys = pyimport("sys"); pushfirst!(PyVector(sys."path"), SRC)
fa = pyimport("fbp_advanced")
include(joinpath(SRC, "KernelTomoRecons.jl")); include(joinpath(SRC, "PhantomImage.jl"))
include(joinpath(SRC, "PoissonKR.jl"));         include(joinpath(SRC, "NoiseGen.jl"))
using .KernelTomoRecons, .MyPhantomTestImg, .PoissonKR, .NoiseGen

M = 64; N = 32; h = div(M, 2); γ = 2^10; I0 = 300.0; σ = 0.05; p_max = 5.0
arcs = [180.0, 135.0, 90.0]
ωs = 2.0 .^ (-10:2:0); σ2s = [0.0, 1e-2, 1e-1]; νs = 2.0 .^ (-14:2:-2); K = 4

img = 10 .* MyPhantomTestImg.shepp_logan(M)
rmse(rec) = sqrt(sum((img .- rec) .^ 2) / (M^2 * π / 4))
function arc_weights(θ, A)                    # trapezoid weights on sorted angles covering the arc [0, A] (rad)
    n = length(θ); w = similar(θ)
    for k in 1:n
        lo = k == 1 ? 0.0 : (θ[k-1] + θ[k]) / 2; hi = k == n ? A : (θ[k] + θ[k+1]) / 2
        w[k] = hi - lo                            # sum(w) = A; for A = π this is the usual full-circle rule
    end
    return w
end

res = Dict{Float64,Any}()
for A in arcs
    @info "arc = $(A) deg"
    Random.seed!(123); θdeg = sort(rand(N)) .* A; θ = deg2rad.(θdeg)
    sino = py"radon"(img, θdeg) ./ h
    ns = noisy_sinogram(sino; I0=I0, σ=σ, p_max=p_max, rng=MersenneTwister(11)); s = ns.scale
    pix = (ns.y ./ s) .* h
    w = arc_weights(θ, deg2rad(A))
    f(win, c) = fa.advanced_fbp(pix, θdeg; window=win, cutoff=c, angle_weights=w)
    fb = [(("hann", c), f("hann", c)) for c in (0.3, 0.5, 0.7, 1.0)]; push!(fb, (("ramp", 1.0), f("ramp", 1.0)))
    ib = argmin([rmse(r) for (_, r) in fb]); rec_fbp = fb[ib][2]
    W = thrd_gweight(M, θ, γ); back = thrd_gbckproj(M, θ, γ)
    cvg = cv_angle_gaussian(W, vec(ns.y), M, νs; K=K); rec_g = gker_recons(ns.y, back, W, νs[argmin(cvg)]) ./ s
    cv = cv_angle_pg(W, ns.pseudo, I0, ωs, σ2s; K=K); a, b = Tuple(argmin(cv))
    rec_pg = poisson_recons(ns.pseudo, I0, back, W, ωs[a]; σ2=σ2s[b]) ./ s
    res[A] = (fbp=rec_fbp, fbp_par=fb[ib][1], g=rec_g, pg=rec_pg)
    @printf("A=%5.0f°  FBP(%s) %.2f | KR-Gauss(log) %.2f | KR-PG %.2f (ω=2^%d,σ²=%g)\n", A, fb[ib][1], rmse(rec_fbp), rmse(rec_g), rmse(rec_pg), log2(ωs[a]), σ2s[b])
end

fig = Figure(size=(1400, 1250), fontsize=20)
for (r, A) in enumerate(arcs)
    for (c, (nm, rec)) in enumerate((("FBP", res[A].fbp), ("KR-Gauss(log)", res[A].g), ("KR-PG", res[A].pg)))
        ax = Axis(fig[r, c], title="$(Int(A))° arc: $nm, RMSE $(round(rmse(rec); digits=2))", aspect=DataAspect(), yreversed=true)
        heatmap!(ax, rec', colormap=:greys, colorrange=(0, 10)); hidedecorations!(ax)
    end
end
save(joinpath(OUT, "limited_angle.png"), fig)
@info "done"
