### Adaptive (residual-driven) KR vs Yun's KR vs oracle-Wiener FBP: image phantoms x noise levels (bd blkMgc-dc6, v3f) ###
# Run from yun_RKHS:  julia --project=. -t 8 experiments/akr_benchmark.jl [filter]     Output: output/akr_benchmark/
#   [filter] optionally restricts the configurations, e.g. "chest_high" or "shepp" (substring of "<phantom>_<noise>").
# Smoke test:         KR_AKR_SMOKE=1 julia --project=. -t 8 experiments/akr_benchmark.jl
#
# DATA. Each phantom is a P×P image (P = 512) on the unit disc. Its sinogram is computed with skimage's radon at N = 64
# random angles at the FINE detector pitch (P detectors per angle, x_j = -1 + (j-1)/(P/2)), and Poisson-Gaussian noise is
# applied once to that whole fine sinogram (NoiseGen.noisy_sinogram: counts ~ Poisson(I0 e^{-p}), plus N(0, σ²) on the log
# line integral). All methods draw their rays from this one noisy scan:
#   base       : every 4th detector (M = 128 per angle, 8192 rays)       = the coarse first pass
#   uniform256 : every 2nd detector (16384 rays)                         = same ray budget as adaptive KR, spread uniformly
#   all512     : every detector (32768 rays)                             = everything that was stored (FBP only)
# Noise levels come from the DOSE GRID config/dose_grid.toml ([benchmark] section; override with env KR_DOSE_GRID=path):
#   every phantom x dose x Gaussian share. Dose = realistic incident photons per bin per view (routine 1e5, quarter 2.5e4,
#   LoDoPaB 4096, ultra_low 1e3, stress 1e2); p_max per phantom (Shepp-Logan 5 = head, chest 7); the model's log-domain σ is
#   set by the Gaussian share s at the median object ray, σ² = s/(1-s)/λ_med. Config names: "<phantom>_<dose>_s<100 s>".
#   Primer: writeup/primers/dose_levels.md; inspect a grid with experiments/dose_grid_report.jl.
#   (Before 2026-12 the levels were fixed: low (1e4, σ 0.02), high (1e3, 0.05), very_high (1e2, 0.1) = [fixed] old_* entries.)
#
# METHODS (tuning never sees the truth, except for the oracle FBP, which is deliberately given every advantage):
#   FBP oracle-Wiener : best of {per-angle spectral Wiener with the TRUE signal spectrum and noise power; local (Lee) Wiener with
#                       the TRUE local signal variance and per-ray noise variance, followed by ramp/Hann windows; plain windows},
#                       chosen by the TRUE error (src/fbp_oracle.py). An upper bound for Wiener-type FBP.
#   Yun KR            : Yun & Panaretos' Gaussian-loss KR (W + νI)α = p̂, with γ and ν by hold-out-projection CV.
#   PG-KR             : our Poisson-Gaussian (negative-binomial) KR, γ and ω by hold-out-projection CV.
#   AKR               : adaptive KR = PG-KR on the base scan, then residual-driven refinement (below), same (γ, ω, σ²).
#   PoissonKR         : the PG-KR solver with σ² = 0 (Poisson-only model), on base; only when the data have σ > 0.
# CV on the base scan = full adaptive search; on uniform256 = local search around the base optimum (tune_near).
# CV: src/IncrementalKR.jl (tune_pg / tune_gauss). Both grids are EXTENDED whenever the optimum sits at an edge and then
# refined by half steps, so the kernel width is no longer capped by a fixed grid.
#
# RESIDUAL-DRIVEN REFINEMENT (the region-of-interest rule; no hand-picked regions). For every stored-but-unused ray t the
# current fit predicts p̃_t = W[t,S]α without any solve. Its Pearson residual under the negative-binomial count model is
#     r_t = (N_t - λ̃_t) / sqrt(λ̃_t (1 + σ² λ̃_t)),   λ̃_t = I0 e^{-p̃_t},
# which has mean 0 and variance 1 wherever the fit already explains the data (valid at any photon count, unlike log-domain
# residuals). Averaging r_t² over the w candidates within ±SMOOTH base detectors at the same angle gives a score with null mean
# 1 and standard deviation ≈ sqrt((2 + 1/λ̃)/w). A ray is SIGNIFICANT if its score exceeds 1 + Z·sd. Each round adds the most
# significant rays (at most BUDGET/4), refits by warm-started Fisher scoring on the bordered factor, and recomputes the
# residuals. It stops when no ray is significant or the budget (8192 extra rays, i.e. 16384 in total) is used. The "regions of
# interest" are therefore exactly the places where the measured data disagree with the current reconstruction.
#
# METRICS on the 256×256 grid (disc): PSNR, PSNR-HVS, UQI, UQI-HVS (Egiazarian et al., src/hvs_metrics.py; peak = true range),
# and relative L2 error over the whole image, over the EDGE region (pixels within 1 px of the 10%
# strongest gradients of the true image: where the detail is) and over the rest (SMOOTH region). Times are wall-clock and include tuning.

using LinearAlgebra, Random, Statistics, Printf, Dates, Serialization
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
const ROOT = dirname(@__DIR__)
const SRC = joinpath(ROOT, "src")
const SMOKE = get(ENV, "KR_AKR_SMOKE", "0") == "1"
const OUT = joinpath(ROOT, "output", SMOKE ? "akr_benchmark_smoke" : "akr_benchmark"); mkpath(OUT)
const FILTER = isempty(ARGS) ? "" : ARGS[1]
const PROG = joinpath(OUT, "progress$(isempty(FILTER) ? "" : "_" * FILTER).txt"); isfile(PROG) && rm(PROG)
progress(msg) = (open(io -> println(io, Dates.format(now(), "HH:MM:SS"), "  ", msg), PROG, "a"); println(msg); flush(stdout); nothing)
sys = pyimport("sys"); pushfirst!(PyVector(sys."path"), SRC)
fo = pyimport("fbp_oracle"); skt = pyimport("skimage.transform"); hvs = pyimport("hvs_metrics")   # PSNR-HVS / UQI-HVS
include(joinpath(SRC, "KernelTomoRecons.jl")); include(joinpath(SRC, "PhantomImage.jl")); include(joinpath(SRC, "NoiseGen.jl"))
include(joinpath(SRC, "KRRays.jl")); include(joinpath(SRC, "IncrementalKR.jl")); include(joinpath(SRC, "DoseGrid.jl"))
using .KernelTomoRecons, .MyPhantomTestImg, .NoiseGen, .KRRays, .IncrementalKR, .DoseGrid
const KTR = KernelTomoRecons

## ---------------------------------------------------------------- settings
const M, N = SMOKE ? (32, 16) : (128, 64)        # base detectors per angle, angles
const RATIO = 4; const P = M * RATIO               # fine detectors per angle = phantom resolution
const K = 3; const SMOOTH = 2; const Z = 3.0; const MAXROUNDS = 8
const BUDGET = M * N                                # extra rays allowed for AKR (doubles the base scan)
const GRID = load_grid(get(ENV, "KR_DOSE_GRID", DoseGrid.DEFAULT_GRID))   # config/dose_grid.toml, [benchmark] section
const NOISE = noise_levels(GRID, "benchmark")
chest(cls) = first(sort(filter(f -> endswith(f, ".png"), readdir(joinpath(ROOT, "medicalData", "Data", "test", cls); join=true))))
const PHANTOMS = filter(ph -> first(ph) in GRID["benchmark"]["phantoms"],
                        ["shepp_logan" => 10 .* MyPhantomTestImg.shepp_logan(P),
                         "chest" => 10 .* Matrix{Float64}(py"load"(chest("normal"), P))])
const FBP_WIN = [("ramp", 1.0), ("hann", 1.0), ("hann", 0.7), ("hann", 0.5), ("hann", 0.35)]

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
relerr(A, T, mask) = norm((A .- T)[mask]) / norm(T[mask])

"""Local CV search for a larger ray set, around a known optimum (lg, lw) from the base scan: log2γ ∈ {lg, lg+1} (finer data
support a narrower kernel, never a wider one) and, per γ, an extended/refined log2 search over the penalty started at lw±1.
`cvf(W, xs)` returns the CV scores of the penalties 2.^xs for Gram matrix W. Returns (γ, penalty, info) like tune_pg."""
function tune_near(cvf, gramfn, lg, lw; lo=-24, hi=24)
    best = Dict{Float64,Tuple{Float64,Float64}}()
    for l in (lg, lg + 1)
        W = gramfn(round(Int, 2.0^l))
        b, D = search_log2(xs -> cvf(W, xs), [lw - 1, lw, lw + 1]; step=1, lo=lo, hi=hi)
        best[l] = (b, D[b])
    end
    l = argmin(k -> best[k][2], collect(keys(best))); b = best[l][1]
    return round(Int, 2.0^l), 2.0^b, (; log2γ=l, log2ω=b, log2ν=b, near=best)
end

## ---------------------------------------------------------------- one configuration
function run_config(pname, img, lvl::NoiseLevel; seed=1)
    nname = lvl.name; tag = "$(pname)_$(nname)"
    rng = MersenneTwister(123); Φ = sort(rand(rng, N)) .* pi; θdeg = rad2deg.(Φ)
    xf = collect(-1 .+ (0:P-1) ./ (P ÷ 2))
    clean = Matrix{Float64}(skt.radon(img, θdeg)) ./ (P ÷ 2)          # P × N line integrals at the fine detectors
    pmax = p_max_for(GRID, pname)                                       # dose grid: p_max per phantom, I0 per view, σ from share
    I0, σ = DoseGrid.resolve(GRID, lvl, clean .* (pmax / maximum(clean)), N)
    ns = noisy_sinogram(clean; I0=I0, σ=σ, p_max=pmax, rng=MersenneTwister(seed))
    scale = ns.scale; ptrue = ns.p; Ncount = ns.pseudo; Y = ns.y        # p in scaled units (max pmax)
    ray(j, i) = (i - 1) * P + j
    φall = repeat(Φ; inner=P); xall = repeat(xf; outer=N); Nall = vec(Ncount); Yall = vec(Y)
    sets = Dict("base" => [ray(j, i) for i in 1:N for j in 1:RATIO:P],
                "uniform256" => [ray(j, i) for i in 1:N for j in 1:2:P],
                "all512" => [ray(j, i) for i in 1:N for j in 1:P])
    cand = [ray(j, i) for i in 1:N for j in 2:P if (j - 1) % RATIO != 0]  # angle-major, sorted
    g = collect(-1 .+ (0:P÷2-1) ./ (P ÷ 4)); truth = img[1:2:end, 1:2:end]
    disc = [hypot(zx, zy) < 1 for zy in g, zx in g]
    gr = zeros(size(truth)); for a in 2:size(truth, 1)-1, b in 2:size(truth, 2)-1
        gr[a, b] = hypot(truth[a+1, b] - truth[a-1, b], truth[a, b+1] - truth[a, b-1])
    end
    # strongest 10% of true gradients; for piecewise-constant phantoms (> 90% zero gradients) every nonzero gradient
    thr = max(quantile(gr[disc], 0.9), 1e-6 * maximum(gr))
    jump = disc .& (gr .> thr); edge = falses(size(truth))
    for a in axes(truth, 1), b in axes(truth, 2)
        jump[a, b] || continue
        edge[max(1, a - 1):min(end, a + 1), max(1, b - 1):min(end, b + 1)] .= true
    end
    edge .&= disc; smooth = disc .& .!edge
    rows = []; imgs = Dict{String,Matrix{Float64}}(); extra = Dict{String,Any}()
    function record(method, rays, t, rec; note="")
        imgs[method] = rec
        r = (config=tag, phantom=pname, noise=nname, dose=lvl.dose, I0=I0, share=lvl.share, sigma=σ, p_max=pmax, method=method, rays=rays, seconds=t,
             full=relerr(rec, truth, disc), edge=relerr(rec, truth, edge), smooth=relerr(rec, truth, smooth),
             (Symbol(k) => Float64(v) for (k, v) in hvs.metrics(truth, rec, disc) if k in ("psnr", "psnr_hvs", "uqi", "uqi_hvs"))...,
             note=note)
        push!(rows, r)
        progress(@sprintf("[%s] %-24s rays %6d | %7.1f s | full %.4f | edge %.4f | smooth %.4f | PSNR %.2f PSNR-HVS %.2f UQI %.3f UQI-HVS %.3f  %s",
                          tag, method, rays, t, r.full, r.edge, r.smooth, r.psnr, r.psnr_hvs, r.uqi, r.uqi_hvs, note))
    end
    progress(@sprintf("[%s] I0=%g σ=%g (share %.2f) p_max=%g: mean photons on the dimmest ray %.2f; %d candidates for refinement",
                      tag, I0, σ, lvl.share, pmax, I0 * exp(-pmax), length(cand)))

    ## ---- FBP oracle-Wiener on base / uniform256 / all512
    λall = I0 .* exp.(-vec(ptrue)); vall = 1 ./ λall .+ σ^2                # true variance of the log line integral
    for (sname, step) in (("base", RATIO), ("uniform256", 2), ("all512", 1))
        js = 1:step:P; h = length(js) ÷ 2
        y = Y[js, :] ./ scale .* h; c = ptrue[js, :] ./ scale .* h; v = reshape(vall, P, N)[js, :] ./ scale^2 .* h^2
        cands = Dict{String,Matrix{Float64}}()
        t1 = @elapsed (cands["spectral"] = fo.oracle_wiener_fbp(y, c, v, θdeg, g))
        for wl in (3, 5, 9)
            yl = fo.oracle_local_wiener(y, c, v, wl)
            for (wn, co) in FBP_WIN; cands["local$(wl)+$(wn)$(co)"] = fo.window_fbp(yl, θdeg, g; window=wn, cutoff=co); end
        end
        for (wn, co) in FBP_WIN; cands["$(wn)$(co)"] = fo.window_fbp(y, θdeg, g; window=wn, cutoff=co); end
        best = argmin(k -> relerr(cands[k], truth, disc), collect(keys(cands)))
        record("FBP-oracle/$sname", length(sets[sname]), t1, cands[best]; note="best: $best")
    end

    ## ---- Yun KR and PG-KR on base and uniform256 (both tuned by CV)
    tuned = Dict{String,Any}()
    for sname in ("base", "uniform256")
        S = sets[sname]; φS, xS = φall[S], xall[S]; folds = angle_folds(φS, K)
        gfn = γ -> Matrix(gram(φS, xS, γ))
        t = @elapsed begin
            γ, ν, info = sname == "base" ? tune_gauss(gfn, Yall[S], folds) :
                         tune_near((W, xs) -> cv_gauss(W, Yall[S], 2.0 .^ xs, folds), gfn, tuned["base_gauss"].log2γ, tuned["base_gauss"].log2ν; lo=-30, hi=10)
            α = gauss_coefs(Matrix(gram(φS, xS, γ)), Yall[S], ν)
        end
        tuned["$(sname)_gauss"] = info
        record("YunKR/$sname", length(S), t, render_rays(α, φS, xS, γ, g, g) ./ scale;
               note=@sprintf("γ=2^%.1f ν=2^%.1f", info.log2γ, info.log2ν))
        t = @elapsed begin
            γ, ω, info = sname == "base" ? tune_pg(gfn, Nall[S], I0, σ^2, folds) :
                         tune_near((W, xs) -> cv_pg(W, Nall[S], I0, 2.0 .^ xs, σ^2, folds), gfn, tuned["base_pg"].log2γ, tuned["base_pg"].log2ω)
            st = KRState(gblock_for(γ), φS, xS, Nall[S], I0, ω, σ^2; cap=length(S) + (sname == "base" ? BUDGET : 0))
            fit!(st)
        end
        tuned["$(sname)_pg"] = info
        record("PG-KR/$sname", length(S), t, render_rays(st.α, st.φ, st.x, γ, g, g) ./ scale;
               note=@sprintf("γ=2^%.1f ω=2^%.1f", info.log2γ, info.log2ω))
        sname == "base" && (extra["base_state"] = (st, γ, ω, t))
        if sname == "base" && σ > 0                      # Poisson-only model (ignores the Gaussian part); = PG-KR when σ = 0
            t = @elapsed begin
                γp, ωp, infop = tune_pg(gfn, Nall[S], I0, 0.0, folds)
                sp = KRState(gblock_for(γp), φS, xS, Nall[S], I0, ωp, 0.0); fit!(sp)
            end
            tuned["base_poisson"] = infop
            record("PoissonKR/base", length(S), t, render_rays(sp.α, sp.φ, sp.x, γp, g, g) ./ scale;
                   note=@sprintf("γ=2^%.1f ω=2^%.1f", infop.log2γ, infop.log2ω))
            sp = nothing; GC.gc()
        end
        sname == "uniform256" && (st = nothing; GC.gc())
    end

    ## ---- AKR: residual-driven refinement from the base PG-KR fit
    st, γ, ω, t_base = extra["base_state"]; delete!(extra, "base_state")
    unused = trues(length(cand)); chosen = Int[]; rounds = []
    t_ref = @elapsed for rd in 1:MAXROUNDS
        U = findall(unused); length(chosen) >= BUDGET && break
        p̃, _ = predict_unmeasured(st, φall[cand[U]], xall[cand[U]])
        λ̃ = I0 .* exp.(-p̃); r2 = (Nall[cand[U]] .- λ̃) .^ 2 ./ (λ̃ .* (1 .+ σ^2 .* λ̃))
        sc, w, lm = smooth_detector(cand[U], r2, λ̃)
        thr = 1 .+ Z .* sqrt.((2 .+ 1 ./ lm) ./ w)
        sig = findall(sc .> thr)
        push!(rounds, (round=rd, mean_r2=mean(r2), significant=length(sig), rays=length(chosen)))
        rd == 1 && (extra["round1_score"] = (cand[U], sc ./ thr))
        progress(@sprintf("[%s]   AKR round %d: mean r² %.2f, %d significant candidates", tag, rd, mean(r2), length(sig)))
        isempty(sig) && break
        m = min(length(sig), BUDGET ÷ 4, BUDGET - length(chosen))
        pick = sort(U[sig[partialsortperm((sc ./ thr)[sig], 1:m; rev=true)]])
        unused[pick] .= false; append!(chosen, cand[pick])
        extend!(st, φall[cand[pick]], xall[cand[pick]], Nall[cand[pick]]); fit!(st)
    end
    record("AKR", nrays(st), t_base + t_ref, render_rays(st.α, st.φ, st.x, γ, g, g) ./ scale;
           note=@sprintf("%d rounds, +%d rays (base %.0f s + refinement %.0f s)", length(rounds), length(chosen), t_base, t_ref))
    extra["chosen"] = chosen; extra["rounds"] = rounds
    st = nothing; GC.gc()

    serialize(joinpath(OUT, "$(tag).jls"), (; tag, rows, imgs, truth, edge, disc, g, Φ, P, RATIO, cand, extra, tuned))
    return rows
end

"Moving average along the detector, per angle, over the sorted candidate list `R` (window ±SMOOTH base spacings).
Returns the mean of `s`, the window size and the mean of `λ` in the window."
function smooth_detector(R, s, λ)
    out = similar(s); w = similar(s); lm = similar(s); halfw = SMOOTH * RATIO
    ang = (R .- 1) .÷ P; jdet = (R .- 1) .% P
    lo = 1
    while lo <= length(R)
        hi = lo; while hi < length(R) && ang[hi+1] == ang[lo]; hi += 1; end
        ks = jdet[lo:hi]; cs = cumsum(vcat(0.0, s[lo:hi])); cl = cumsum(vcat(0.0, λ[lo:hi])); n = hi - lo + 1
        a = 1; b = 1
        for j in 1:n
            while ks[a] < ks[j] - halfw; a += 1; end
            while b < n && ks[b+1] <= ks[j] + halfw; b += 1; end
            w[lo+j-1] = b - a + 1
            out[lo+j-1] = (cs[b+1] - cs[a]) / w[lo+j-1]; lm[lo+j-1] = (cl[b+1] - cl[a]) / w[lo+j-1]
        end
        lo = hi + 1
    end
    return out, w, lm
end

## ---------------------------------------------------------------- run
progress("start: M=$M N=$N P=$P threads=$(Threads.nthreads()) smoke=$SMOKE filter=\"$FILTER\"")
allrows = []
csv = joinpath(OUT, "results$(isempty(FILTER) ? "" : "_" * FILTER).csv")
function write_csv(rows)
    open(csv, "w") do io
        cols = keys(rows[1]); println(io, join(cols, ","))
        for r in rows; println(io, join([replace(string(getfield(r, c)), "," => ";") for c in cols], ",")); end
    end
end
# order: noise levels by decreasing Gaussian share (the mixed-noise configs first), then phantoms; CSV rewritten after each
for lvl in sort(NOISE; by=l -> -(isnan(l.share) ? -1.0 : l.share)), (pname, img) in PHANTOMS
    occursin(FILTER, "$(pname)_$(lvl.name)") || continue
    append!(allrows, run_config(pname, img, lvl)); write_csv(allrows)
end
progress("ALL DONE -> $csv")
