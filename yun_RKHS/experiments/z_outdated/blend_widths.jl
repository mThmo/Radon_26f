### Edge-adaptive blend: KR-PG at two kernel widths, combined by a data-estimated edge mask (bd blkMgc-oqy.12) ###
# Run from yun_RKHS:  julia --project=. -t 8 experiments/blend_widths.jl [filter regex]      Output: output/blend_widths/
# Rebuilds EXACTLY the base scans of experiments/akr_benchmark.jl (same angles, noise seed, dose grid; 8192 rays; true σ²).
#   sharp : KR-PG at the benchmark's CV choice (γc, ωc), read from output/akr_benchmark/results.csv (no new search)
#   smooth: KR-PG at γc / 2^WIDER (a wider kernel), ω re-tuned by the full count-likelihood CV (polish_omega from ωc)
#   blend : f = m·sharp + (1 - m)·smooth with an edge mask m in [0, 1] estimated from the SMOOTH fit only (no truth):
#           hard q   pixels whose gradient magnitude is above the q-quantile in the disc, dilated by one pixel
#           soft     ramp from the 0.8- to the 0.95-quantile of the gradient, then a 3x3 box blur
#           oracle   the true detail region (benchmark definition: top 10% of the TRUE gradient, dilated) - upper bound only
# Metrics: NRMSE over the disc, its edge and smooth parts (benchmark regions), PSNR-HVS. One noise realization.
# Figures (figures/<config>_blend.png) with every image also saved in figures/panels/<config>_blend/ (panels.jl).

using LinearAlgebra, Random, Statistics, Printf, Dates, Serialization, CairoMakie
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
sys = pyimport("sys"); pushfirst!(PyVector(sys."path"), SRC)
skt = pyimport("skimage.transform"); hvs = pyimport("hvs_metrics")
include(joinpath(SRC, "KernelTomoRecons.jl")); include(joinpath(SRC, "PhantomImage.jl")); include(joinpath(SRC, "NoiseGen.jl"))
include(joinpath(SRC, "KRRays.jl")); include(joinpath(SRC, "IncrementalKR.jl")); include(joinpath(SRC, "DoseGrid.jl"))
include(joinpath(SRC, "StagedKR.jl")); include(joinpath(@__DIR__, "panels.jl"))
using .KernelTomoRecons, .MyPhantomTestImg, .NoiseGen, .KRRays, .IncrementalKR, .DoseGrid, .StagedKR
const KTR = KernelTomoRecons

const M, N, RATIO, K = 128, 64, 4, 3; const P = M * RATIO
const WIDER = parse(Float64, get(ENV, "KR_BLEND_WIDER", "2"))          # octaves wider for the smooth fit
const FILTER = isempty(ARGS) ? "" : ARGS[1]
const OUT = joinpath(ROOT, "output", get(ENV, "KR_BLEND_OUT", "blend_widths")); const FIG = joinpath(OUT, "figures"); mkpath(FIG)
const PROG = joinpath(OUT, "progress.txt"); isfile(PROG) && rm(PROG)
progress(msg) = (open(io -> println(io, Dates.format(now(), "HH:MM:SS"), "  ", msg), PROG, "a"); println(msg); flush(stdout); nothing)
const GRID = load_grid(); const NOISE = noise_levels(GRID, "benchmark")
chest(cls) = first(sort(filter(f -> endswith(f, ".png"), readdir(joinpath(ROOT, "medicalData", "Data", "test", cls); join=true))))
const PHANTOMS = ["shepp_logan" => 10 .* MyPhantomTestImg.shepp_logan(P), "chest" => 10 .* Matrix{Float64}(py"load"(chest("normal"), P))]
gram(φ, x, γ) = gram_rays(φ, x, γ; gind=KTR.gind_ker, ginn=KTR.ginn_pr)
function cross_block(φT, xT, φS, xS, γ)
    W = Matrix{Float64}(undef, length(φT), length(φS)); g = Int64(γ)
    Threads.@threads for s in eachindex(φS)
        for r in eachindex(φT)
            @inbounds W[r, s] = φT[r] == φS[s] ? KTR.gind_ker(xT[r], xS[s], g) : KTR.ginn_pr(xT[r], xS[s], φT[r] - φS[s], 0.0, g)
        end
    end
    return W
end
gblock_for(γ) = (φT, xT, φS, xS) -> (φT === φS && xT === xS) ? Matrix(gram(φT, xT, γ)) : cross_block(φT, xT, φS, xS, γ)
nrmse(A, T, mask) = norm((A .- T)[mask]) / norm(T[mask])

## ---- edge masks (image-space, from a reconstruction)
function gradmag(A)
    G = zeros(size(A))
    for a in 2:size(A, 1)-1, b in 2:size(A, 2)-1; G[a, b] = hypot(A[a+1, b] - A[a-1, b], A[a, b+1] - A[a, b-1]); end
    return G
end
dilate(J) = (E = falses(size(J)); for a in axes(J, 1), b in axes(J, 2)
    J[a, b] && (E[max(1, a - 1):min(end, a + 1), max(1, b - 1):min(end, b + 1)] .= true); end; E)
hard_mask(A, disc, q) = (G = gradmag(A); Float64.(dilate(disc .& (G .> quantile(G[disc], q))) .& disc))
function soft_mask(A, disc; lo=0.8, hi=0.95)
    G = gradmag(A); a, b = quantile(G[disc], lo), quantile(G[disc], hi)
    m = clamp.((G .- a) ./ (b - a), 0, 1) .* disc; s = zeros(size(m))
    for i in 2:size(m, 1)-1, j in 2:size(m, 2)-1; s[i, j] = mean(@view m[i-1:i+1, j-1:j+1]); end
    return s .* disc
end

## ---- benchmark CV choices
bench = Dict{Tuple{String,String},Dict{String,String}}()
let L = readlines(joinpath(ROOT, "output", "akr_benchmark", "results.csv")), H = split(L[1], ",")
    for l in L[2:end]; v = split(l, ","); d = Dict(String(H[i]) => String(v[i]) for i in eachindex(H)); bench[(d["config"], d["method"])] = d; end
end
lgw(note) = (m = match(r"γ=2\^([-\d.]+) [ων]=2\^([-\d.]+)", note); (parse(Float64, m[1]), parse(Float64, m[2])))

rows = []
progress("start: WIDER=$WIDER octaves, threads=$(Threads.nthreads()), filter=\"$FILTER\"")
for lvl in sort(NOISE; by=l -> -l.share), (pname, img) in PHANTOMS
    tag = "$(pname)_$(lvl.name)"; occursin(Regex(FILTER), tag) || continue
    t0 = time()
    Φ = sort(rand(MersenneTwister(123), N)) .* pi; θdeg = rad2deg.(Φ); xf = collect(-1 .+ (0:P-1) ./ (P ÷ 2))
    clean = Matrix{Float64}(skt.radon(img, θdeg)) ./ (P ÷ 2)
    pmax = p_max_for(GRID, pname); I0, σ = DoseGrid.resolve(GRID, lvl, clean .* (pmax / maximum(clean)), N)
    ns = noisy_sinogram(clean; I0=I0, σ=σ, p_max=pmax, rng=MersenneTwister(1)); scale = ns.scale
    S = [(i - 1) * P + j for i in 1:N for j in 1:RATIO:P]
    φS = repeat(Φ; inner=P)[S]; xS = repeat(xf; outer=N)[S]; NS = vec(ns.pseudo)[S]; folds = angle_folds(φS, K)
    g = collect(-1 .+ (0:P÷2-1) ./ (P ÷ 4)); truth = img[1:2:end, 1:2:end]; disc = [hypot(zx, zy) < 1 for zy in g, zx in g]
    gr = gradmag(truth); thr = max(quantile(gr[disc], 0.9), 1e-6 * maximum(gr))
    edge = dilate(disc .& (gr .> thr)) .& disc; smooth = disc .& .!edge
    lgc, lwc = lgw(bench[(tag, "PG-KR/base")]["note"])
    fitimg(γ, ω) = (st = KRState(gblock_for(γ), φS, xS, NS, I0, ω, σ^2); fit!(st); render_rays(st.α, st.φ, st.x, γ, g, g) ./ scale)
    sharp = fitimg(round(Int, 2.0^lgc), 2.0^lwc)
    γs = round(Int, 2.0^(lgc - WIDER))
    lws, _ = polish_omega(Matrix(gram(φS, xS, γs)), NS, I0, σ^2, folds, lwc; step=1.0)
    smoothimg = fitimg(γs, 2.0^lws)
    imgs = Dict("sharp" => sharp, "smooth" => smoothimg); masks = Dict{String,Matrix{Float64}}()
    for q in (0.8, 0.9, 0.95); masks["hard q$q"] = hard_mask(smoothimg, disc, q); end
    masks["soft"] = soft_mask(smoothimg, disc); masks["oracle"] = Float64.(edge)
    for (k, m) in masks; imgs["blend " * k] = m .* sharp .+ (1 .- m) .* smoothimg; end
    function rec(method, A, note)
        h = hvs.metrics(truth, A, disc)
        r = (config=tag, method=method, full=nrmse(A, truth, disc), edge=nrmse(A, truth, edge), smooth=nrmse(A, truth, smooth),
             psnr_hvs=Float64(h["psnr_hvs"]), log2γ_sharp=lgc, log2ω_sharp=lwc, log2γ_smooth=lgc - WIDER, log2ω_smooth=lws, note=note)
        push!(rows, r)
        progress(@sprintf("[%s] %-16s NRMSE %.4f  edge %.4f  smooth %.4f  PSNR-HVS %.2f  %s", tag, method, r.full, r.edge, r.smooth, r.psnr_hvs, note))
    end
    rec("sharp", sharp, @sprintf("γ=2^%.1f ω=2^%.1f (benchmark CV)", lgc, lwc))
    rec("smooth", smoothimg, @sprintf("γ=2^%.1f ω=2^%.1f (ω by CV)", lgc - WIDER, lws))
    for k in ["hard q0.8", "hard q0.9", "hard q0.95", "soft", "oracle"]
        rec("blend " * k, imgs["blend "*k], k == "oracle" ? "uses the TRUE image (upper bound)" : "mask from the smooth fit only")
    end
    serialize(joinpath(OUT, "$(tag).jls"), (; tag, truth, disc, edge, imgs, masks, lgc, lwc, lws))
    ## figure: truth | smooth | sharp | blend soft | blend oracle | soft mask, with |error| row; every image also as a panel
    show = ["smooth", "sharp", "blend soft", "blend oracle"]; R = filter(r -> r.config == tag, rows)
    emax = quantile(vcat([abs.(imgs[k] .- truth)[disc] for k in show]...), 0.995); cr = extrema(truth[disc])
    pdir = panel_dir(FIG, "$(tag)_blend"); fig = Figure()
    for (c, k) in enumerate(["truth"; show; "mask"])
        A = k == "truth" ? truth : k == "mask" ? masks["soft"] : imgs[k]
        r = findfirst(r -> r.method == k, R)
        t = k == "truth" ? "truth" : k == "mask" ? "edge mask m\n(soft, from the smooth fit)" :
            @sprintf("%s\nNRMSE %.3f (edge %.3f, smooth %.3f)", k, R[r].full, R[r].edge, R[r].smooth)
        ax = Axis(fig[2, c]; title=t, titlesize=11, aspect=DataAspect(), yreversed=true)
        cm, rng = k == "mask" ? (:blues, (0.0, 1.0)) : (:grays, cr)
        heatmap!(ax, permutedims(ifelse.(disc, A, NaN)); colormap=cm, colorrange=rng, nan_color=:white); hidedecorations!(ax); hidespines!(ax)
        save_panel(pdir, k, A; mask=disc, colormap=cm, colorrange=rng)
        (k == "truth" || k == "mask") && continue
        ax2 = Axis(fig[3, c]; aspect=DataAspect(), yreversed=true)
        heatmap!(ax2, permutedims(ifelse.(disc, abs.(A .- truth), NaN)); colormap=:inferno, colorrange=(0, emax), nan_color=:white)
        hidedecorations!(ax2); hidespines!(ax2)
        save_panel(pdir, k * "_error", abs.(A .- truth); mask=disc, colormap=:inferno, colorrange=(0, emax))
    end
    Label(fig[3, 1], "|error|\n(shared scale,\n0 to $(round(emax, sigdigits=2)))"; tellwidth=false, fontsize=11)
    Label(fig[1, :], @sprintf("%s — KR-PG at γ=2^%.0f (sharp) and 2^%.0f (smooth), blended by an edge mask", tag, lgc, lgc - WIDER); fontsize=14, font=:bold)
    for c in 1:6; colsize!(fig.layout, c, Fixed(200)); end
    rowsize!(fig.layout, 2, Fixed(200)); rowsize!(fig.layout, 3, Fixed(200)); rowgap!(fig.layout, 6); resize_to_layout!(fig)
    save(joinpath(FIG, "$(tag)_blend.png"), fig)
    open(joinpath(OUT, "results.csv"), "w") do io
        cols = keys(rows[1]); println(io, join(cols, ","))
        for r in rows; println(io, join([replace(string(getfield(r, c)), "," => ";") for c in cols], ",")); end
    end
    progress(@sprintf("[%s] done in %.0f s", tag, time() - t0))
end
progress("ALL DONE")
