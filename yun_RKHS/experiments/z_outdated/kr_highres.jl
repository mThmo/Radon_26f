### Very high-resolution KR vs FBP (256 × 256, 64 angles) with smooth "interpolated" renders ###
# Run from yun_RKHS:  julia --project=. -t 8 experiments/kr_highres.jl      (~1.5-2.5 h)
# Writes output/kr_highres/{results.csv, compare_<img>.png, zoom_<img>.png, progress.txt}.
#
# Images: two chest-CT slices (normal: tested before at 64/128; squamous-cell: new). I0 ∈ {30, 300}, σ = 0.1.
# Problem size NM = 16384, so dense W is 2 GB; the M²×NM backprojection matrix (8.6 GB) is never formed:
# images are evaluated with KRRender.kr_render, which also renders f̂ on a finer 512×512 grid (the RKHS
# reconstruction is a smooth function, so it can be evaluated anywhere; FBP only gives the pixel grid).
#
# Parameters, "CV-lite" to fit the time budget: σ² = 0.01 fixed (what full CV chose at 128×128), γ ∈ {2^5, 2^6, 2^7}
# around the 128×128 choice for chest images, ω ∈ {2^-2, …, 2^6}; 3-fold hold-out-projection CV on noise draw 1.
# Errors on an independent draw 2. FBP best = best window chosen with the TRUE image (oracle).

using LinearAlgebra, Random, Statistics, Printf, Dates
using CairoMakie
using PyCall
py"""
import numpy as np
from skimage.transform import radon
from PIL import Image
def load(path, M):
    im = Image.open(path).convert('L'); w, h = im.size; s = max(w, h)
    sq = Image.new('L', (s, s), 0); sq.paste(im, ((s - w) // 2, (s - h) // 2))
    a = np.asarray(sq.resize((M, M), Image.BICUBIC), dtype=float) / 255.0
    a = np.clip(a, 0.0, 1.0)
    y, x = np.mgrid[:M, :M]; r = np.hypot(x - (M - 1) / 2, y - (M - 1) / 2)
    a[r > M / 2 - 1] = 0.0
    return a
"""
const ROOT = dirname(@__DIR__)
const SRC = joinpath(ROOT, "src")
const OUT = joinpath(ROOT, "output", "kr_highres"); mkpath(OUT)
const PROG = joinpath(OUT, "progress.txt")
progress(msg) = (open(io -> println(io, Dates.format(now(), "HH:MM:SS"), "  ", msg), PROG, "a"); nothing)
sys = pyimport("sys"); pushfirst!(PyVector(sys."path"), SRC)
fa = pyimport("fbp_advanced")
include(joinpath(SRC, "KernelTomoRecons.jl")); include(joinpath(SRC, "PoissonKR.jl"))
include(joinpath(SRC, "NoiseGen.jl"));         include(joinpath(SRC, "KRRender.jl"))
using .KernelTomoRecons, .PoissonKR, .NoiseGen, .KRRender

## ---------------------------------------------------------------- sanity check of the renderer (small problem)
let Ms = 24, Φs = sort(rand(MersenneTwister(1), 6)) .* pi, γ = 2^6
    α = randn(MersenneTwister(2), Ms * length(Φs))
    ref = reshape(reshape(thrd_gbckproj(Ms, Φs, γ), :, Ms * length(Φs)) * α, Ms, Ms)
    err = maximum(abs, kr_render(α, Ms, Φs, γ, Ms) .- ref) / maximum(abs, ref)
    progress(@sprintf("renderer check: max rel diff vs thrd_gbckproj = %.2e", err))
    err < 1e-10 || error("kr_render disagrees with thrd_gbckproj")
end

## ---------------------------------------------------------------- configuration
M = 256; N = 64; h = div(M, 2); p_max = 5.0; σ = 0.1; I0s = [30.0, 300.0]; K = 3; Mfine = 512
γs = [2^5, 2^6, 2^7]; ωs = 2.0 .^ (-2:2:6); σ2 = 0.01   # ω grid shifted up: CV kept choosing the top edge of lower grids
fbp_grid = vcat([("hann", c) for c in (0.3, 0.5, 0.7, 1.0)], [("hamming", 0.5), ("shepp-logan", 1.0)])
chest(cls) = first(sort(filter(f -> endswith(f, ".png"), readdir(joinpath(ROOT, "medicalData", "Data", "test", cls); join=true))))
images = ["chest_normal" => 10 .* Matrix{Float64}(py"load"(chest("normal"), M)),
          "chest_squamous" => 10 .* Matrix{Float64}(py"load"(chest("squamous.cell.carcinoma"), M))]
Random.seed!(123); ang = sort(rand(N)); ang_deg = 180.0 .* ang; ang_rad = pi .* ang
relerr(img, rec) = norm(img .- rec) / norm(img)
draw(sino, name, I0, d) = noisy_sinogram(sino; I0=I0, σ=σ, p_max=p_max, rng=MersenneTwister(7000d + round(Int, I0) + sum(Int, codeunits(name))))
sinos = Dict(name => py"radon"(img, ang_deg) ./ h for (name, img) in images)
fbp(ns, w, c) = fa.advanced_fbp((ns.y ./ ns.scale) .* h, ang_deg; window=w, cutoff=c, angle_weights=true)
progress("start M=$M N=$N (NM=$(M*N)), threads=$(Threads.nthreads())")

## ---------------------------------------------------------------- CV-lite over (γ, ω) on draw 1
cv = Dict{Tuple{String,Float64,Int},Vector{Float64}}()
for γ in γs
    t = @elapsed W = thrd_gweight(M, ang_rad, γ)
    progress(@sprintf("Gram γ=2^%d built (%.0f s)", log2(γ), t))
    for (name, _) in images, I0 in I0s
        ns = draw(sinos[name], name, I0, 1)
        t = @elapsed (cv[(name, I0, γ)] = vec(cv_angle_pg(W, ns.pseudo, I0, ωs, [σ2]; K=K)))
        progress(@sprintf("CV γ=2^%d %s I0=%g: scores %s (%.0f s)", log2(γ), name, I0, string(round.(cv[(name, I0, γ)]; digits=4)), t))
    end
    W = nothing; GC.gc()
end

## ---------------------------------------------------------------- final fits on draw 2 (grouped by chosen γ)
choice = Dict((name, I0) => begin
    γb = argmin(γ -> minimum(cv[(name, I0, γ)]), γs); (γb, ωs[argmin(cv[(name, I0, γb)])])
end for (name, _) in images for I0 in I0s)
rows = []; recs = Dict{Tuple{String,Float64},Any}()
for γ in unique(first.(values(choice)))
    W = thrd_gweight(M, ang_rad, γ)
    for (name, img) in images, I0 in I0s
        choice[(name, I0)][1] == γ || continue
        ω = choice[(name, I0)][2]
        ns1 = draw(sinos[name], name, I0, 1); ns = draw(sinos[name], name, I0, 2)
        wbest = fbp_grid[argmin([relerr(img, fbp(ns1, w, c)) for (w, c) in fbp_grid])]
        t = @elapsed α = poisson_coefs(ns.pseudo, I0, W, ω; σ2=σ2)
        kr = kr_render(α, M, ang_rad, γ, M) ./ ns.scale
        fine = I0 == I0s[1] ? kr_render(α, M, ang_rad, γ, Mfine) ./ ns.scale : nothing
        f_best = fbp(ns, wbest...)
        push!(rows, (image=name, I0=I0, γ=γ, ω=ω, σ2=σ2, fbp_window="$(wbest[1]) $(wbest[2])",
                     fbp_ramp=relerr(img, fbp(ns, "ramp", 1.0)), fbp_wiener=relerr(img, fbp(ns, "wiener", 1.0)),
                     fbp_best=relerr(img, f_best), kr_pg=relerr(img, kr)))
        recs[(name, I0)] = (fbp=f_best, kr=kr, fine=fine)
        progress(@sprintf("final %s I0=%g γ=2^%d ω=2^%d: FBP best %.3f  KR-PG %.3f  (fit %.0f s)", name, I0, log2(γ), log2(ω), rows[end].fbp_best, rows[end].kr_pg, t))
    end
    W = nothing; GC.gc()
end

## ---------------------------------------------------------------- outputs
open(joinpath(OUT, "results.csv"), "w") do io
    println(io, join(string.(keys(rows[1])), ","))
    for r in rows; println(io, join(string.(values(r)), ",")); end
end
for (name, img) in images
    f = Figure(size=(2400, 1650), fontsize=26)
    for (r, I0) in enumerate(I0s)
        row = first(filter(x -> x.image == name && x.I0 == I0, rows))
        for (c, (ttl, A)) in enumerate((("truth", img), (@sprintf("FBP best* (I0=%d): %.3f", I0, row.fbp_best), recs[(name, I0)].fbp),
                                         (@sprintf("KR-PG (I0=%d): %.3f", I0, row.kr_pg), recs[(name, I0)].kr)))
            ax = Axis(f[r, c], title=ttl, aspect=DataAspect(), yreversed=true); hidedecorations!(ax)
            heatmap!(ax, A', colormap=:greys, colorrange=(0, maximum(img)))
        end
    end
    save(joinpath(OUT, "compare_$(name).png"), f)
    # zoom: central region at I0 = 30, pixel grid (FBP, KR at 256) vs KR evaluated on the 512 grid
    z = recs[(name, I0s[1])]; lo, hi = div(M, 4) + 1, 3 * div(M, 4); lo2, hi2 = div(Mfine, 4) + 1, 3 * div(Mfine, 4)
    g = Figure(size=(2400, 820), fontsize=26)
    for (c, (ttl, A)) in enumerate((("truth (256 px)", img[lo:hi, lo:hi]), ("FBP best* (256 px)", z.fbp[lo:hi, lo:hi]),
                                     ("KR-PG on 256 grid", z.kr[lo:hi, lo:hi]), ("KR-PG evaluated on 512 grid", z.fine[lo2:hi2, lo2:hi2])))
        ax = Axis(g[1, c], title=ttl, aspect=DataAspect(), yreversed=true); hidedecorations!(ax)
        heatmap!(ax, A', colormap=:greys, colorrange=(0, maximum(img)), interpolate=false)
    end
    save(joinpath(OUT, "zoom_$(name).png"), g)
end
progress("ALL DONE")
