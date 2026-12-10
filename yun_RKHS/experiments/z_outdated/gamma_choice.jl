### Choosing the kernel width γ: is CV's choice too narrow, and do simple fixes help? (bd blkMgc-oqy.14) ###
# Run from yun_RKHS:  julia --project=. -t 8 experiments/gamma_choice.jl [filter regex]     Output: output/gamma_choice/
# Same base scans as experiments/akr_benchmark.jl (8192 rays, true σ²). For each γ on a ladder 2^7..2^11 (2^11 = the cap):
# ω by the KR-PG count-likelihood CV (per-ray held-out losses kept), ν by Yun's unweighted Gaussian CV, and the KR-PG fit at its ω.
# Rules for γ:  CV (current) = argmin KR-PG CV;  1-SE = widest γ whose CV is not worse than the CV choice by more than one paired
# standard error over the 64 held-out angles;  Yun CV = argmin of the unweighted CV (then ω by KR-PG CV);  oracle = best NRMSE (truth).
# Diagnosis being tested: at s = 0 the KR-PG CV weights rays by 1/v, v = e^p/I0, a range of e^{p_max} (~1100x on chest), which
# favours the high-count rays at the body outline and so narrow γ. Truth only for reporting.  KR_GC_SMOKE=1: two γ only.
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
const SMOKE = get(ENV, "KR_GC_SMOKE", "0") == "1"
const FILTER = isempty(ARGS) ? "" : ARGS[1]
const OUT = joinpath(ROOT, "output", get(ENV, "KR_GC_OUT", SMOKE ? "gamma_choice_smoke" : "gamma_choice")); const FIG = joinpath(OUT, "figures"); mkpath(FIG)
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

## ---- benchmark CV choices
bench = Dict{Tuple{String,String},Dict{String,String}}()
let L = readlines(joinpath(ROOT, "output", "akr_benchmark", "results.csv")), H = split(L[1], ",")
    for l in L[2:end]; v = split(l, ","); d = Dict(String(H[i]) => String(v[i]) for i in eachindex(H)); bench[(d["config"], d["method"])] = d; end
end
lgw(note) = (m = match(r"γ=2\^([-\d.]+) [ων]=2\^([-\d.]+)", note); (parse(Float64, m[1]), parse(Float64, m[2])))

## ---- per-ray CV losses (copy of IncrementalKR.cv_pg that keeps each held-out ray's loss; mean over rays = cv_pg's score)
function cv_pg_rays(W, N, I0, ωs, σ2, folds; tol=1e-7)
    p̂ = -log.(max.(N, 1.0) ./ I0); L = zeros(length(N), length(ωs))
    for k in sort(unique(folds))
        T = findall(==(k), folds); S = findall(!=(k), folds); WTS = W[T, S]
        st = KRState(view(W, S, S), N[S], I0, ωs[1], σ2)
        for (a, ω) in enumerate(ωs)
            a > 1 && set_omega!(st, ω); fit!(st; tol=tol)
            pT = WTS * st.α; ṽ = exp.(pT) ./ I0 .+ σ2
            L[T, a] .= (p̂[T] .- pT) .^ 2 ./ (2 .* ṽ) .+ 0.5 .* log.(ṽ)
        end
    end
    return L
end

const LG = SMOKE ? [8.0, 9.0] : collect(7.0:11.0)                        # γ ladder (cap 2^11 = 1/(2Δ²))
const RULES = ["CV (current)", "1-SE (paired, by angle)", "γ by Yun CV, ω by PG CV", "oracle (truth)"]

rows = []; summ = []
progress("start: γ ladder 2^$(LG), threads=$(Threads.nthreads()), filter=\"$FILTER\"")
for lvl in sort(NOISE; by=l -> -l.share), (pname, img) in PHANTOMS
    tag = "$(pname)_$(lvl.name)"; occursin(Regex(FILTER), tag) || continue
    t0 = time()
    Φ = sort(rand(MersenneTwister(123), N)) .* pi; θdeg = rad2deg.(Φ); xf = collect(-1 .+ (0:P-1) ./ (P ÷ 2))
    clean = Matrix{Float64}(skt.radon(img, θdeg)) ./ (P ÷ 2)
    pmax = p_max_for(GRID, pname); I0, σ = DoseGrid.resolve(GRID, lvl, clean .* (pmax / maximum(clean)), N)
    ns = noisy_sinogram(clean; I0=I0, σ=σ, p_max=pmax, rng=MersenneTwister(1)); scale = ns.scale
    S = [(i - 1) * P + j for i in 1:N for j in 1:RATIO:P]
    φS = repeat(Φ; inner=P)[S]; xS = repeat(xf; outer=N)[S]; NS = vec(ns.pseudo)[S]; YS = vec(ns.y)[S]; folds = angle_folds(φS, K)
    angid = [searchsortedfirst(Φ, a) for a in φS]
    g = collect(-1 .+ (0:P÷2-1) ./ (P ÷ 4)); truth = img[1:2:end, 1:2:end]; disc = [hypot(zx, zy) < 1 for zy in g, zx in g]
    gr = gradmag(truth); thr = max(quantile(gr[disc], 0.9), 1e-6 * maximum(gr))
    edge = dilate(disc .& (gr .> thr)) .& disc; smooth = disc .& .!edge
    _, lwc = lgw(bench[(tag, "PG-KR/base")]["note"]); _, lνc = lgw(bench[(tag, "YunKR/base")]["note"])
    per = Dict{Float64,Any}()
    for lg in LG
        W = Matrix(gram(φS, xS, round(Int, 2.0^lg)))
        cache = Dict{Float64,Vector{Float64}}()
        fpg(xs) = (L = cv_pg_rays(W, NS, I0, 2.0 .^ xs, σ^2, folds); for (j, x) in enumerate(xs); cache[float(x)] = L[:, j]; end; vec(mean(L; dims=1)))
        lw, D = search_log2(fpg, [lwc - 1, lwc, lwc + 1]; step=1.0, lo=-24, hi=24)
        lν, Dy = search_log2(xs -> cv_gauss(W, YS, 2.0 .^ xs, folds), [lνc - 2, lνc, lνc + 2]; step=2.0, lo=-30, hi=10)
        st = KRState(W, NS, I0, 2.0^lw, σ^2); fit!(st)
        A = render_rays(st.α, φS, xS, round(Int, 2.0^lg), g, g) ./ scale
        h = hvs.metrics(truth, A, disc)
        angloss = [mean(cache[lw][angid .== a]) for a in 1:N]          # mean held-out loss per angle (each angle held out once)
        per[lg] = (; A, lw, cv=D[lw], lν, yun=Dy[lν], angloss, full=nrmse(A, truth, disc), edge=nrmse(A, truth, edge),
                   smooth=nrmse(A, truth, smooth), psnr_hvs=Float64(h["psnr_hvs"]))
        progress(@sprintf("[%s] γ=2^%-4.1f PG: ω=2^%-5.1f CV %.5f | Yun: ν=2^%-5.1f CV %.6f | NRMSE %.4f edge %.4f smooth %.4f",
                          tag, lg, lw, D[lw], lν, Dy[lν], per[lg].full, per[lg].edge, per[lg].smooth))
        st = nothing; W = nothing; GC.gc()
    end
    ## the three data-driven rules + the oracle
    lA = LG[argmin([per[l].cv for l in LG])]
    se(l) = (d = per[l].angloss .- per[lA].angloss; (mean(d), std(d) / sqrt(N)))
    lB = minimum(l for l in LG if (m = se(l); m[1] <= m[2]))            # widest γ not worse than the CV choice by > 1 paired SE
    lC = LG[argmin([per[l].yun for l in LG])]
    lO = LG[argmin([per[l].full for l in LG])]
    for l in LG
        m = se(l)
        push!(rows, (config=tag, log2γ=l, log2ω=per[l].lw, pg_cv=per[l].cv, d_vs_cv=m[1], se_paired=m[2], log2ν_yun=per[l].lν,
                     yun_cv=per[l].yun, full=per[l].full, edge=per[l].edge, smooth=per[l].smooth, psnr_hvs=per[l].psnr_hvs))
    end
    for (rule, l) in zip(RULES, [lA, lB, lC, lO])
        push!(summ, (config=tag, rule=rule, log2γ=l, full=per[l].full, edge=per[l].edge, smooth=per[l].smooth, psnr_hvs=per[l].psnr_hvs,
                     vs_current_pct=100 * (per[l].full / per[lA].full - 1)))
    end
    progress(@sprintf("[%s] γ: CV 2^%g (%.4f) | 1-SE 2^%g (%.4f) | Yun-CV 2^%g (%.4f) | oracle 2^%g (%.4f); %.0f s", tag,
                      lA, per[lA].full, lB, per[lB].full, lC, per[lC].full, lO, per[lO].full, time() - t0))
    serialize(joinpath(OUT, "$tag.jls"), Dict("LG" => LG, "per" => per, "truth" => truth, "disc" => disc))
    for (f, R) in [("results.csv", rows), ("summary.csv", summ)]
        open(joinpath(OUT, f), "w") do io
            cols = keys(R[1]); println(io, join(cols, ","))
            for r in R; println(io, join([string(getfield(r, c)) for c in cols], ",")); end
        end
    end
end

## ---- figure: NRMSE vs γ per configuration, with each rule's choice marked (a plot without images: no panels needed)
cfgs = unique(r.config for r in rows)
if !isempty(cfgs)
    fig = Figure(size=(300 * min(4, length(cfgs)), 260 * cld(length(cfgs), 4)))
    cols = Makie.wong_colors(); marks = [:circle, :rect, :diamond, :star5]
    for (i, c) in enumerate(cfgs)
        R = [r for r in rows if r.config == c]; Sm = [s for s in summ if s.config == c]
        ax = Axis(fig[cld(i, 4), mod1(i, 4)]; title=c, titlesize=11, xlabel="log₂ γ", ylabel=mod1(i, 4) == 1 ? "NRMSE" : "")
        lines!(ax, [r.log2γ for r in R], [r.full for r in R]; color=:gray40, linewidth=2)
        for (j, s) in enumerate(Sm)
            scatter!(ax, [s.log2γ], [s.full]; color=cols[j], marker=marks[j], markersize=14 - 2j, strokecolor=:white, strokewidth=1,
                     label=s.rule)
        end
        i == 1 && axislegend(ax; position=:rt, labelsize=8, framevisible=false)
    end
    save(joinpath(FIG, "gamma_choice.png"), fig)
end
progress("ALL DONE")
