### Sum kernel K = K(γ1) + c·K(γ2), γ2 = γ1/4: a two-scale KR-PG in ONE solve (bd blkMgc-oqy.13, quick test) ###
# Run from yun_RKHS:  julia --project=. -t 8 experiments/sum_kernel.jl [filter regex]      Output: output/sum_kernel/
# Same base scans as experiments/akr_benchmark.jl (8192 rays, true σ²). γ1 = the benchmark's CV width for KR-PG. The Gram matrix of
# the sum kernel is W1 + c·W2 (both closed form) and the reconstruction is f = Σ α (P* k̃_γ1 + c P* k̃_γ2), so one Fisher solve.
# For c ∈ {0, 2^-6, 2^-4, 2^-2, 1} (c = 0: plain KR-PG) ω is re-tuned by the full count-likelihood CV (polish_omega); c is chosen by
# the same CV score. Truth only for reporting. Figures keep every image as its own panel (panels.jl).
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
const WIDER = parse(Float64, get(ENV, "KR_SUM_WIDER", "2"))            # γ2 = γ1 / 2^WIDER
const FILTER = isempty(ARGS) ? "" : ARGS[1]
const OUT = joinpath(ROOT, "output", get(ENV, "KR_SUM_OUT", "sum_kernel")); const FIG = joinpath(OUT, "figures"); mkpath(FIG)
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

const CS = [0.0; 2.0 .^ (-6:2:0)]                                     # c = 0 is plain KR-PG at γ1

rows = []
progress("start: γ2 = γ1 / 2^$WIDER, c ∈ $CS, threads=$(Threads.nthreads()), filter=\"$FILTER\"")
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
    lgc, lwc = lgw(bench[(tag, "PG-KR/base")]["note"]); γ1 = round(Int, 2.0^lgc); γ2 = round(Int, 2.0^(lgc - WIDER))
    W1 = Matrix(gram(φS, xS, γ1)); W2 = Matrix(gram(φS, xS, γ2))
    res = Dict{Float64,Any}()
    for c in CS
        W = c == 0 ? W1 : W1 .+ c .* W2
        lw, D = polish_omega(W, NS, I0, σ^2, folds, lwc; step=1.0)
        st = KRState(W, NS, I0, 2.0^lw, σ^2); fit!(st)
        A = render_rays(st.α, φS, xS, γ1, g, g) ./ scale
        c > 0 && (A .+= c .* render_rays(st.α, φS, xS, γ2, g, g) ./ scale)
        h = hvs.metrics(truth, A, disc)
        res[c] = (; A, cv=D[lw], lw)
        r = (config=tag, c=c, log2γ1=lgc, log2γ2=lgc - WIDER, log2ω=lw, cv=D[lw], full=nrmse(A, truth, disc), edge=nrmse(A, truth, edge),
             smooth=nrmse(A, truth, smooth), psnr_hvs=Float64(h["psnr_hvs"]), chosen=false)
        push!(rows, r)
        progress(@sprintf("[%s] c=%-8s ω=2^%-5.1f CV %.5f | NRMSE %.4f  edge %.4f  smooth %.4f  PSNR-HVS %.2f", tag,
                          c == 0 ? "0 (PG)" : "2^$(round(Int, log2(c)))", lw, D[lw], r.full, r.edge, r.smooth, r.psnr_hvs))
        st = nothing; W = nothing; GC.gc()
    end
    cbest = CS[argmin([res[c].cv for c in CS])]
    for (i, r) in enumerate(rows); r.config == tag && r.c == cbest && (rows[i] = merge(r, (; chosen=true))); end
    rc = rows[findfirst(r -> r.config == tag && r.c == cbest, rows)]; r0 = rows[findfirst(r -> r.config == tag && r.c == 0, rows)]
    progress(@sprintf("[%s] CV picks c=%s: NRMSE %.4f vs plain KR-PG %.4f (%+.1f%%); edge %.4f vs %.4f; smooth %.4f vs %.4f; %.0f s", tag,
                      cbest == 0 ? "0" : "2^$(round(Int, log2(cbest)))", rc.full, r0.full, 100 * (rc.full / r0.full - 1), rc.edge, r0.edge,
                      rc.smooth, r0.smooth, time() - t0))
    ## figure: truth | plain KR-PG | sum kernel (CV's c), with |error| row; every image also as a panel
    show = [(0.0, "KR-PG, γ=2^$(round(Int, lgc))"), (cbest, "sum kernel, c by CV")]
    emax = quantile(vcat([abs.(res[c].A .- truth)[disc] for (c, _) in show]...), 0.995); cr = extrema(truth[disc])
    pdir = panel_dir(FIG, "$(tag)_sumkernel"); fig = Figure()
    for (col, (c, name)) in enumerate([(NaN, "truth"); show])
        A = isnan(c) ? truth : res[c].A; rr = isnan(c) ? nothing : rows[findfirst(r -> r.config == tag && r.c == c, rows)]
        t = isnan(c) ? "truth" : @sprintf("%s\nc=%s · NRMSE %.3f\n(edge %.3f, smooth %.3f)", name, c == 0 ? "0" : "2^$(round(Int, log2(c)))", rr.full, rr.edge, rr.smooth)
        ax = Axis(fig[2, col]; title=t, titlesize=11, aspect=DataAspect(), yreversed=true)
        heatmap!(ax, permutedims(ifelse.(disc, A, NaN)); colormap=:grays, colorrange=cr, nan_color=:white); hidedecorations!(ax); hidespines!(ax)
        save_panel(pdir, isnan(c) ? "truth" : (c == 0 ? "KR-PG" : "sum_kernel"), A; mask=disc, colormap=:grays, colorrange=cr)
        isnan(c) && continue
        ax2 = Axis(fig[3, col]; aspect=DataAspect(), yreversed=true)
        heatmap!(ax2, permutedims(ifelse.(disc, abs.(A .- truth), NaN)); colormap=:inferno, colorrange=(0, emax), nan_color=:white)
        hidedecorations!(ax2); hidespines!(ax2)
        save_panel(pdir, (c == 0 ? "KR-PG" : "sum_kernel") * "_error", abs.(A .- truth); mask=disc, colormap=:inferno, colorrange=(0, emax))
    end
    Label(fig[3, 1], "|error|\n(shared scale,\n0 to $(round(emax, sigdigits=2)))"; tellwidth=false, fontsize=11)
    Label(fig[1, :], "$tag — K = K(γ1) + c·K(γ1/4)"; fontsize=14, font=:bold)
    for col in 1:3; colsize!(fig.layout, col, Fixed(220)); end
    rowsize!(fig.layout, 2, Fixed(220)); rowsize!(fig.layout, 3, Fixed(220)); rowgap!(fig.layout, 6); resize_to_layout!(fig)
    save(joinpath(FIG, "$(tag)_sumkernel.png"), fig)
    open(joinpath(OUT, "results.csv"), "w") do io
        cols = keys(rows[1]); println(io, join(cols, ","))
        for r in rows; println(io, join([string(getfield(r, c)) for c in cols], ",")); end
    end
    W1 = nothing; W2 = nothing; GC.gc()
end
progress("ALL DONE")
