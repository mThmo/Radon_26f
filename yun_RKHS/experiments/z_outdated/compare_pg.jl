### Poisson-Gaussian comparison: kernel reconstruction (KR) vs windowed FBP ###
# Run from yun_RKHS:   julia --project=. experiments/compare_pg.jl      (config at the top; ~10-20 min at defaults)
# Needs src/KernelTomoRecons.jl, PhantomImage.jl, PoissonKR.jl, NoiseGen.jl, fbp_windows.py. Writes PNGs to output/compare_pg/.
#
# All methods see the SAME noisy data (NoiseGen: Poisson(I0 e^-p) counts, then Gaussian σ on the line integral).
#   FBP ramp / FBP tuned : fbp_windows.windowed_fbp on y (tuned = best window by true RMSE: oracle, generous)
#   KR-Gauss(log)        : Yun & Panaretos' KR (squared loss) on y,           ν  chosen by hold-out-angle CV
#   KR-Poisson           : PG solver with σ² = 0 (shot noise only),           ω  chosen by hold-out-angle CV
#   KR-PG                : PG solver, weights v = 1/λ + σ²,                   (ω, σ²) chosen by hold-out-angle CV
# CV never sees the ground truth. "oracle" columns give the best RMSE on the same parameter grid, for reference.

using LinearAlgebra, Random, Statistics, Printf
using CairoMakie
using PyCall
py"""
import numpy as np
from skimage.transform import radon
"""
const SRC = joinpath(dirname(@__DIR__), "src")
const OUT = joinpath(dirname(@__DIR__), "output", "compare_pg"); mkpath(OUT)
sys = pyimport("sys"); pushfirst!(PyVector(sys."path"), SRC)
fw = pyimport("fbp_windows")

include(joinpath(SRC, "KernelTomoRecons.jl")); include(joinpath(SRC, "PhantomImage.jl"))
include(joinpath(SRC, "PoissonKR.jl"));         include(joinpath(SRC, "NoiseGen.jl"))
using .KernelTomoRecons, .MyPhantomTestImg, .PoissonKR, .NoiseGen

## ---------------------------------------------------------------- configuration
M::Int64 = 64                       # mesh points
N::Int64 = 32                       # angles (random, sorted)
γ::Int64 = 2^10                     # Gaussian-kernel parameter
I0s = [100.0, 300.0, 1000.0, 3000.0]  # photons per ray ("I0 slider" as a static sweep)
σ_true = 0.05                       # Gaussian noise std (rescaled line-integral units); σ² = σ_true²
p_max = 5.0                         # max line integral after rescaling (worst ray sees I0·e^-5 photons)
ωs  = 2.0 .^ (-10:2:0)              # regularization grid (penalty ω‖f‖²)
σ2s = [0.0, 1e-3, 1e-2, 1e-1]       # σ² candidates for CV (0 = pure Poisson)
νs  = 2.0 .^ (-14:2:-2)             # ridge grid for KR-Gauss(log)
K = 5                               # CV folds (whole projections held out)
fig_I0 = 300.0                      # which I0 gets the image figure
seed = 1
h = div(M, 2)

img = 10 .* MyPhantomTestImg.shepp_logan(M)
Random.seed!(123); ang = sort(rand(N)); ang_deg = 180.0 .* ang; ang_rad = pi .* ang
sino = py"radon"(img, ang_deg) ./ h
mse(rec) = sum((img .- rec) .^ 2) / (M^2 * π / 4)        # mean squared error over the disk (paper normalization)
rmse(rec) = sqrt(mse(rec))

@info "building Gram matrix (M=$M, N=$N, γ=$γ)"
W = thrd_gweight(M, ang_rad, γ); back = thrd_gbckproj(M, ang_rad, γ)

fbp_grid = vcat([("ramp", 1.0, 1.0)],
                [(w, c, 1.0) for w in ("hann", "hamming", "cosine", "shepp-logan") for c in (0.3, 0.5, 0.7, 1.0)],
                [("gaussian", 1.0, s) for s in (0.5, 1.0, 1.5, 2.0, 3.0)])
fbp_rec(y_scaled_phantom_units, w, c, sg) =                  # y in phantom units / pixel units
    fw.windowed_fbp(y_scaled_phantom_units .* h, ang_deg; window=w, cutoff=c, sigma=sg, angle_weights=true)

results = Dict{Float64,Any}(); recs = Dict{Float64,Any}()
for I0 in I0s
    @info "I0 = $I0"
    ns = noisy_sinogram(sino; I0=I0, σ=σ_true, p_max=p_max, rng=MersenneTwister(seed + round(Int, I0)))
    s = ns.scale
    y_ph = ns.y ./ s                                         # noisy sinogram back in unit-ball phantom units
    to_img(vecα) = reshape(reshape(back, :, M * N) * vecα, M, M) ./ s

    # --- FBP
    fb = [(g, rmse(fbp_rec(y_ph, g...))) for g in fbp_grid]
    ramp = first(fb)[2]; gbest, fbest = fb[argmin(last.(fb))]
    rec_fbp = fbp_rec(y_ph, gbest...)

    # --- KR-Gauss(log): ν by hold-out-angle CV
    Y = vec(ns.y); cvg = cv_angle_gaussian(W, Y, M, νs; K=K)
    νcv = νs[argmin(cvg)]
    rg(ν) = gker_recons(ns.y, back, W, ν) ./ s
    rec_g = rg(νcv); rg_or = minimum(rmse(rg(ν)) for ν in νs)

    # --- KR-PG / KR-Poisson: (ω, σ²) by hold-out-angle CV
    cv = cv_angle_pg(W, ns.pseudo, I0, ωs, σ2s; K=K)
    a, b = Tuple(argmin(cv)); ωcv, σ2cv = ωs[a], σ2s[b]
    rec_pg = poisson_recons(ns.pseudo, I0, back, W, ωcv; σ2=σ2cv) ./ s
    a0 = argmin(cv[:, 1]); rec_po = poisson_recons(ns.pseudo, I0, back, W, ωs[a0]; σ2=0.0) ./ s
    orc(σ2) = minimum(rmse(poisson_recons(ns.pseudo, I0, back, W, ω; σ2=σ2) ./ s) for ω in ωs)
    pg_or = minimum(orc(σ2) for σ2 in σ2s); po_or = orc(0.0)

    results[I0] = (ramp=ramp, fbp=fbest, fbp_params=gbest, g=rmse(rec_g), g_or=rg_or, ν=νcv,
                   po=rmse(rec_po), po_or=po_or, ωpo=ωs[a0], pg=rmse(rec_pg), pg_or=pg_or, ω=ωcv, σ2=σ2cv,
                   mse_fbp=mse(rec_fbp), mse_pg=mse(rec_pg), cv=cv)
    recs[I0] = (ns=ns, fbp=rec_fbp, g=rec_g, po=rec_po, pg=rec_pg)
end

## ---------------------------------------------------------------- report
@printf("\nRMSE vs ground truth  (M=%d, N=%d random angles, σ=%.3g (σ²=%.2g); CV picks params without the truth)\n", M, N, σ_true, σ_true^2)
@printf("%8s | %9s %9s | %-14s | %-14s | %-14s | %-14s\n", "I0", "FBP ramp", "FBP best", "KR-Gauss(log)", "KR-Poisson", "KR-PG", "(oracle on grid)")
for I0 in I0s
    r = results[I0]
    @printf("%8g | %9.3f %9.3f | %6.3f (ν=2^%d) | %6.3f (ω=2^%d) | %6.3f (ω=2^%d,σ²=%g) | G %.3f  Po %.3f  PG %.3f\n",
            I0, r.ramp, r.fbp, r.g, log2(r.ν), r.po, log2(r.ωpo), r.pg, log2(r.ω), r.σ2, r.g_or, r.po_or, r.pg_or)
end
println("\nMSE (= RMSE²) at I0 = $fig_I0:  FBP best ", round(results[fig_I0].mse_fbp; digits=3), "   KR-PG ", round(results[fig_I0].mse_pg; digits=3))

## ---------------------------------------------------------------- figures
let r = recs[fig_I0], res = results[fig_I0]
    fig = Figure(size=(1300, 1300), fontsize=22)
    function panel(pos, title, A; cmap=:greys, cr=nothing)
        ax = Axis(fig[pos...][1, 1], title=title, aspect=DataAspect(), yreversed=true)
        hm = cr === nothing ? heatmap!(ax, A', colormap=cmap) : heatmap!(ax, A', colormap=cmap, colorrange=cr)
        hidedecorations!(ax); Colorbar(fig[pos...][1, 2], hm)
    end
    lim = (minimum(img), maximum(img)); elim = (-4.0, 4.0)
    panel((1, 1), "True image", img; cr=lim)
    ax = Axis(fig[1, 2][1, 1], title="Noisy sinogram y (I0=$(Int(fig_I0)), σ=$σ_true)", xlabel="angle (deg)", ylabel="detector")
    heatmap!(ax, ang_deg, 1:M, (r.ns.y ./ r.ns.scale)', colormap=:greys)
    panel((1, 3), "Effective λ (counts) = I0·exp(-y)", log10.(r.ns.pseudo); cr=nothing)
    fb = res.fbp_params
    panel((2, 1), "FBP $(fb[1]) (c=$(fb[2]), σ=$(fb[3])): RMSE $(round(res.fbp; digits=2))", r.fbp; cr=lim)
    panel((2, 2), "FBP error", img .- r.fbp; cmap=:balance, cr=elim)
    panel((2, 3), "KR-Gauss(log): RMSE $(round(res.g; digits=2))", r.g; cr=lim)
    panel((3, 1), "KR-PG (ω=2^$(Int(log2(res.ω))), σ²=$(res.σ2)): RMSE $(round(res.pg; digits=2))", r.pg; cr=lim)
    panel((3, 2), "KR-PG error", img .- r.pg; cmap=:balance, cr=elim)
    panel((3, 3), "KR-Poisson (σ²=0): RMSE $(round(res.po; digits=2))", r.po; cr=lim)
    save(joinpath(OUT, "pg_recons_I0_$(Int(fig_I0)).png"), fig)

    f2 = Figure(size=(900, 600), fontsize=22)
    ax2 = Axis(f2[1, 1], xscale=log10, xlabel="I0 (photons per ray)", ylabel="RMSE vs truth", title="KR vs FBP, σ=$σ_true")
    for (nm, key) in (("FBP ramp", :ramp), ("FBP best window", :fbp), ("KR-Gauss(log)", :g), ("KR-Poisson", :po), ("KR-PG", :pg))
        scatterlines!(ax2, I0s, [getproperty(results[I], key) for I in I0s], label=nm)
    end
    axislegend(ax2; position=:rt); save(joinpath(OUT, "pg_rmse_vs_I0.png"), f2)

    f3 = Figure(size=(900, 600), fontsize=22)
    ax3 = Axis(f3[1, 1], xlabel="log₂ ω", ylabel="hold-out-angle CV score", title="CV at I0=$(Int(fig_I0)) (min = chosen)")
    for (b, σ2) in enumerate(σ2s); lines!(ax3, log2.(ωs), res.cv[:, b], label="σ²=$σ2"); end
    axislegend(ax3; position=:rt); save(joinpath(OUT, "pg_cv_I0_$(Int(fig_I0)).png"), f3)
end
@info "figures written to $OUT"
