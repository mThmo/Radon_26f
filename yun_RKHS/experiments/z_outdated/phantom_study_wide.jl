### WIDE phantom study (blkMgc-wzc): wider γ grid (down to 2^3), two noise levels σ, four test draws ###
# Same protocol as phantom_study.jl; differences: γ ∈ 2^3..2^10, σ ∈ {0.05, 0.2}, ndraw = 4. Output: output/phantom_study_wide/
### (original header follows) ###
# Run from yun_RKHS:  julia --project=. experiments/phantom_study.jl      (~10-15 min)
# Writes output/phantom_study/{phantom_study.csv, phantom_study.png, example_*.png} and prints a table.
#
# Phantoms: Shepp-Logan, one random-ellipse phantom (clamped ≥ 0), two chest-CT PNG slices from medicalData
# (padded to square, resized, zero outside the unit disc). (The .dcm files in medicalData are raw helical
# projections, not images, and are not used.)  Noise: NoiseGen, I0 ∈ {30, 300}, σ = 0.1, p_max = 5.
#
# Protocol: every tuned parameter is chosen on noise draw 1 and RMSE is reported on draws 2..(1+ndraw).
#   FBP ramp, FBP Wiener   : no parameters
#   FBP best window        : window/cutoff chosen with the TRUE image (oracle; generous to FBP)
#   KR untuned             : γ = 2^10, ω = 2^-4, σ² = 0.01 (fixed a priori)
#   KR-PG γ=2^10           : (ω, σ²) by hold-out-angle CV, kernel width fixed at Yun's default range
#   KR-Gauss / KR-Poisson / KR-PG : all parameters INCLUDING γ by hold-out-angle CV (no ground truth)
# Errors are relative RMSE over the disc, ‖f̂ - f‖ / ‖f‖, so phantoms of different scale are comparable.

using LinearAlgebra, Random, Statistics, Printf, Dates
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
const ROOT = dirname(@__DIR__)
const SRC = joinpath(ROOT, "src")
const OUT = joinpath(ROOT, "output", "phantom_study_wide"); mkpath(OUT)
const PROG = joinpath(OUT, "progress.txt"); progress(msg) = (open(io -> println(io, Dates.format(now(), "HH:MM:SS"), "  ", msg), PROG, "a"); nothing)
sys = pyimport("sys"); pushfirst!(PyVector(sys."path"), SRC)
fa = pyimport("fbp_advanced")
include(joinpath(SRC, "KernelTomoRecons.jl")); include(joinpath(SRC, "PhantomImage.jl"))
include(joinpath(SRC, "PoissonKR.jl"));         include(joinpath(SRC, "NoiseGen.jl"))
using .KernelTomoRecons, .MyPhantomTestImg, .PoissonKR, .NoiseGen

## ---------------------------------------------------------------- configuration
M = 64; N = 32; h = div(M, 2); p_max = 5.0; σs = [0.05, 0.2]; I0s = [30.0, 300.0]; ndraw = 4; K = 3
γs = [2^3, 2^4, 2^5, 2^6, 2^8, 2^10]                        # kernel widths tried by CV (Int64 required by KernelTomoRecons)
γ_default = 2^10
ωs = 2.0 .^ (-8:2:-2); σ2s = [0.0, 1e-2, 1e-1]; νs = 2.0 .^ (-12:2:0)
ν0, ω0, σ20 = 2.0^-6, 2.0^-4, 1e-2                     # untuned KR
fbp_grid = vcat([("hann", c) for c in (0.3, 0.5, 0.7, 1.0)], [("hamming", 0.5), ("shepp-logan", 1.0)])

chest(cls) = first(sort(filter(f -> endswith(f, ".png"),
                                readdir(joinpath(ROOT, "medicalData", "Data", "test", cls); join=true))))
Random.seed!(1); circ = 10 .* max.(MyPhantomTestImg.random_circles(M; n_circles=12), 0.0)
phantoms = ["shepp_logan" => 10 .* MyPhantomTestImg.shepp_logan(M), "circles1" => circ,
            "chest_adeno" => 10 .* Matrix{Float64}(py"load"(chest("adenocarcinoma"), M)),
            "chest_normal" => 10 .* Matrix{Float64}(py"load"(chest("normal"), M))]

Random.seed!(123); ang = sort(rand(N)); ang_deg = 180.0 .* ang; ang_rad = pi .* ang
relerr(img, rec) = norm(img .- rec) / norm(img)          # pixels outside the disc are 0 in both
draw(sino, name, I0, σ, d) = noisy_sinogram(sino; I0=I0, σ=σ, p_max=p_max,
                                            rng=MersenneTwister(1000d + round(Int, I0) + round(Int, 1000σ) + sum(Int, codeunits(name))))
sinos = Dict(name => py"radon"(img, ang_deg) ./ h for (name, img) in phantoms)

## ---------------------------------------------------------------- CV on draw 1, for every γ
G = Dict{Int,Any}()                                     # γ => (W, back)
cvg = Dict{Tuple{String,Float64,Float64,Int},Vector{Float64}}() # Gaussian-loss CV scores over νs
cvp = Dict{Tuple{String,Float64,Float64,Int},Matrix{Float64}}() # PG CV scores over ωs × σ2s
for γ in γs
    @info "γ = 2^$(Int(log2(γ))): Gram matrix + CV"
    W = thrd_gweight(M, ang_rad, γ); G[γ] = (W, thrd_gbckproj(M, ang_rad, γ))
    for (name, _) in phantoms, I0 in I0s, σ in σs
        ns = draw(sinos[name], name, I0, σ, 1)
        cvg[(name, I0, σ, γ)] = cv_angle_gaussian(W, vec(ns.y), M, νs; K=K)
        cvp[(name, I0, σ, γ)] = cv_angle_pg(W, ns.pseudo, I0, ωs, σ2s; K=K)
    end
    progress("CV done γ=2^$(Int(log2(γ)))")
end

## ---------------------------------------------------------------- choose, then test on draws 2..
kr_pg(ns, I0, γ, ω, σ2) = poisson_recons(ns.pseudo, I0, G[γ][2], G[γ][1], ω; σ2=σ2) ./ ns.scale
kr_g(ns, γ, ν) = gker_recons(ns.y, G[γ][2], G[γ][1], ν) ./ ns.scale
fbp(ns, w, c) = fa.advanced_fbp((ns.y ./ ns.scale) .* h, ang_deg; window=w, cutoff=c, angle_weights=true)

rows = []; examples = Dict{Tuple{String,Float64},Any}()
for (name, img) in phantoms, I0 in I0s, σ in σs
    ns1 = draw(sinos[name], name, I0, σ, 1)
    wbest = fbp_grid[argmin([relerr(img, fbp(ns1, w, c)) for (w, c) in fbp_grid])]
    # Gaussian-loss KR: (γ, ν)
    g_γ = argmin(γ -> minimum(cvg[(name, I0, σ, γ)]), γs); g_ν = νs[argmin(cvg[(name, I0, σ, g_γ)])]
    # PG: (γ, ω, σ²); Poisson: (γ, ω) with σ² = 0; PG at the default γ: (ω, σ²)
    pg_γ = argmin(γ -> minimum(cvp[(name, I0, σ, γ)]), γs); a, b = Tuple(argmin(cvp[(name, I0, σ, pg_γ)]))
    po_γ = argmin(γ -> minimum(cvp[(name, I0, σ, γ)][:, 1]), γs); a0 = argmin(cvp[(name, I0, σ, po_γ)][:, 1])
    ad, bd = Tuple(argmin(cvp[(name, I0, σ, γ_default)]))
    for d in 2:(1+ndraw)
        ns = draw(sinos[name], name, I0, σ, d)
        r_pg = kr_pg(ns, I0, pg_γ, ωs[a], σ2s[b]); r_fbp = fbp(ns, wbest...)
        push!(rows, (phantom=name, I0=I0, σ=σ, draw=d,
            fbp_ramp=relerr(img, fbp(ns, "ramp", 1.0)), fbp_wiener=relerr(img, fbp(ns, "wiener", 1.0)), fbp_best=relerr(img, r_fbp),
            kr_untuned=relerr(img, kr_pg(ns, I0, γ_default, ω0, σ20)),
            kr_pg_fixedgamma=relerr(img, kr_pg(ns, I0, γ_default, ωs[ad], σ2s[bd])),
            kr_gauss=relerr(img, kr_g(ns, g_γ, g_ν)),
            kr_poisson=relerr(img, kr_pg(ns, I0, po_γ, ωs[a0], 0.0)),
            kr_pg=relerr(img, r_pg),
            γ_pg=pg_γ, ω_pg=ωs[a], σ2_pg=σ2s[b], γ_gauss=g_γ, γ_poisson=po_γ))
        d == 2 && σ == σs[1] && (examples[(name, I0)] = (fbp=r_fbp, pg=r_pg, wbest=wbest))
    end
end

## ---------------------------------------------------------------- report
methods = [:fbp_ramp, :fbp_wiener, :fbp_best, :kr_untuned, :kr_pg_fixedgamma, :kr_gauss, :kr_poisson, :kr_pg]
labels = ["FBP ramp", "FBP Wiener", "FBP best*", "KR untuned", "KR-PG γ=2^10", "KR-Gauss", "KR-Poisson", "KR-PG"]
open(joinpath(OUT, "phantom_study.csv"), "w") do io
    println(io, join(string.(keys(rows[1])), ","))
    for r in rows; println(io, join(string.(values(r)), ",")); end
end
println("\nRelative RMSE (mean over $(ndraw) test draws). *FBP best uses the true image to pick its window.")
@printf("%-13s %5s |%s| chosen γ (PG, Gauss, Poisson)\n", "phantom", "I0", join([@sprintf(" %12s", l) for l in labels]))
for (name, _) in phantoms, I0 in I0s, σ in σs
    r = filter(x -> x.phantom == name && x.I0 == I0 && x.σ == σ, rows)
    @printf("%-13s %5g σ=%.2f |%s| 2^%d, 2^%d, 2^%d  (σ²_PG=%g)\n", name, I0, σ, join([@sprintf(" %12.3f", mean(getfield.(r, m))) for m in methods]),
            log2(r[1].γ_pg), log2(r[1].γ_gauss), log2(r[1].γ_poisson), r[1].σ2_pg)
end
println("\nOverall mean ± sd of the paired difference to KR-PG (positive = worse than KR-PG):")
for I0 in I0s, σ in σs
    r = filter(x -> x.I0 == I0 && x.σ == σ, rows)
    @printf("I0=%g σ=%.2f: %s\n", I0, σ, join([@sprintf("%s %.3f (%+.3f ± %.3f)", l, mean(getfield.(r, m)), mean(getfield.(r, m) .- getfield.(r, :kr_pg)),
                                              std(getfield.(r, m) .- getfield.(r, :kr_pg))) for (m, l) in zip(methods, labels)], " | "))
end

fig = Figure(size=(1500, 1000), fontsize=16)
for (rr, σ) in enumerate(σs), (c, I0) in enumerate(I0s)
    ax = Axis(fig[rr, c], title="I0=$(Int(I0)), σ=$σ", ylabel="relative RMSE", xticks=(1:length(methods), labels), xticklabelrotation=π / 5)
    r = filter(x -> x.I0 == I0 && x.σ == σ, rows)
    for (i, m) in enumerate(methods)
        scatter!(ax, i .+ 0.06 .* randn(MersenneTwister(i), length(r)), getfield.(r, m); markersize=8)
        scatter!(ax, [i], [mean(getfield.(r, m))]; marker=:hline, markersize=28, color=:black)
    end
end
save(joinpath(OUT, "phantom_study.png"), fig)
for (name, img) in phantoms
    f = Figure(size=(1200, 420), fontsize=16)
    for (c, (ttl, A)) in enumerate((("truth", img), ("FBP best* (I0=30)", examples[(name, 30.0)].fbp), ("KR-PG (I0=30)", examples[(name, 30.0)].pg)))
        ax = Axis(f[1, c], title=ttl, aspect=DataAspect(), yreversed=true); hidedecorations!(ax)
        heatmap!(ax, A', colormap=:greys, colorrange=(0, maximum(img)))
    end
    save(joinpath(OUT, "example_$(name).png"), f)
end
progress("ALL DONE"); @info "done; results in $OUT"
