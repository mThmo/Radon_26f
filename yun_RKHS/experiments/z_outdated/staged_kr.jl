### Staged KR-PG protocol: σ² from raw data, pilot search, angle batches, KR-Res (bd blkMgc-dc6.6.4) ###
# Design and reasoning: writeup/primers/staged_protocol.tex.  Building blocks: src/StagedKR.jl.
# Run from yun_RKHS:  julia --project=. -t 8 experiments/staged_kr.jl [filter]      Output: output/staged_kr/
# Smoke test:         KR_STAGED_SMOKE=1 julia --project=. -t 4 experiments/staged_kr.jl     (P = 128; output/staged_kr_smoke/)
# Env: KR_STAGED_AMAX (angle cap, default 64 = the benchmark's dose), KR_STAGED_POLISH (1: re-score ω with the full CV at the
#      end, default 1), KR_STAGED_COMPARE (1: also tune KR-PG cold with the full CV on the final base set, default 0),
#      KR_STAGED_ANGLES (uniform: iid U[0,π) as in Yun & Panaretos, default; golden: golden-ratio order),
#      KR_STAGED_GCAP (bins: log2γ ≤ gamma_cap(fitted-bin spacing) = 11 at 128 bins, default; none; or a number),
#      KR_STAGED_BASELINE (1: also run Yun KR with its full CV, default 1), KR_STAGED_OUT (output folder name, default staged_kr).
# [filter] is a regex on the config tag, e.g. 'chest_(ultra_low_s0|lodopab_s30|ultra_low_s30)'.
#
# DATA. Angles iid Uniform[0,π) in draw order (or golden-ratio order), so the scan can stop after any batch. The noise-free sinogram has
# detector bins that average over their width (aperture_sinogram, 4x oversampled); Poisson-Gaussian noise as in akr_benchmark,
# dose grid config/dose_grid.toml [benchmark]. All P bins of an acquired angle are recorded (they come with its dose).
# STAGES (the truth is used only for reporting):
#   0  σ̂² from second differences of the pilot's raw data; weight spread ρ.
#   1  pilot: every RATIO-th bin of the first A0 angles; full (γ, ω) search with the PWLS surrogate (tune_pwls); one full fit.
#   2  acquire BATCH angles at a time; test all their bins against the current fit (batch_test); add their fit-pitch bins by
#      bordering (extend!) and refit; stop after a batch with <= F0 significant rays, or at AMAX.
#   3  narrow surrogate re-tune on the base set (tune_near_pwls: γ from γp/2, γp, 2γp, extended either way; the stored Gram
#      is reused), then the ω polish with the full CV.
#   4  KR-Res on the stored bins up to NMAX used rays (16 GB RAM).
# Baseline on the same data and base set: Yun KR with its usual full CV (and, with COMPARE=1, KR-PG with the full CV).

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
const ROOT = dirname(@__DIR__); const SRC = joinpath(ROOT, "src")
const SMOKE = get(ENV, "KR_STAGED_SMOKE", "0") == "1"
const OUT = joinpath(ROOT, "output", get(ENV, "KR_STAGED_OUT", SMOKE ? "staged_kr_smoke" : "staged_kr")); mkpath(OUT)
const FILTER = isempty(ARGS) ? "" : ARGS[1]
const FTAG = replace(FILTER, r"[^A-Za-z0-9_]+" => "-")
const PROG = joinpath(OUT, "progress$(isempty(FILTER) ? "" : "_" * FTAG).txt"); isfile(PROG) && rm(PROG)
progress(msg) = (open(io -> println(io, Dates.format(now(), "HH:MM:SS"), "  ", msg), PROG, "a"); println(msg); flush(stdout); nothing)
sys = pyimport("sys"); pushfirst!(PyVector(sys."path"), SRC)
skt = pyimport("skimage.transform"); hvs = pyimport("hvs_metrics")
include(joinpath(SRC, "KernelTomoRecons.jl")); include(joinpath(SRC, "PhantomImage.jl")); include(joinpath(SRC, "NoiseGen.jl"))
include(joinpath(SRC, "KRRays.jl")); include(joinpath(SRC, "IncrementalKR.jl")); include(joinpath(SRC, "DoseGrid.jl"))
include(joinpath(SRC, "StagedKR.jl"))
using .KernelTomoRecons, .MyPhantomTestImg, .NoiseGen, .KRRays, .IncrementalKR, .DoseGrid, .StagedKR
const KTR = KernelTomoRecons

## ---------------------------------------------------------------- settings
const P = SMOKE ? 128 : 512; const RATIO = 4; const M = P ÷ RATIO          # fine bins per angle; fitted bins per angle
const AMAX = parse(Int, get(ENV, "KR_STAGED_AMAX", SMOKE ? "16" : "64"))
const A0 = SMOKE ? 8 : 32; const BATCH = SMOKE ? 4 : 16                     # pilot angles, angles per batch
const NMAX = SMOKE ? 2 * M * 16 : 16384                                     # used-ray cap (memory: W + factor = 2 NMAX² doubles)
const K = 3; const SMOOTH = 2; const Z = 3.0; const F0 = 0.01; const MAXROUNDS = 8; const OS = 4
const POLISH = get(ENV, "KR_STAGED_POLISH", "1") == "1"; const COMPARE = get(ENV, "KR_STAGED_COMPARE", "0") == "1"
const BASELINE = get(ENV, "KR_STAGED_BASELINE", "1") == "1"
const ANGLES = get(ENV, "KR_STAGED_ANGLES", "uniform"); ANGLES in ("uniform", "golden") || error("KR_STAGED_ANGLES: uniform or golden")
const GCAP = get(ENV, "KR_STAGED_GCAP", "bins")
const LGCAP = GCAP == "bins" ? gamma_cap(2 / M) : GCAP == "none" ? 20.0 : parse(Float64, GCAP)   # log2γ cap for KR-PG searches
const GRID = load_grid(get(ENV, "KR_DOSE_GRID", DoseGrid.DEFAULT_GRID)); const NOISE = noise_levels(GRID, "benchmark")
chest(cls) = first(sort(filter(f -> endswith(f, ".png"), readdir(joinpath(ROOT, "medicalData", "Data", "test", cls); join=true))))
const IMGFN = filter(ph -> first(ph) in GRID["benchmark"]["phantoms"],
                     ["shepp_logan" => (m -> 10 .* MyPhantomTestImg.shepp_logan(m)),
                      "chest" => (m -> 10 .* Matrix{Float64}(py"load"(chest("normal"), m)))])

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

## ---------------------------------------------------------------- one configuration
function run_config(pname, imgfn, lvl::NoiseLevel; seed=1)
    tag = "$(pname)_$(lvl.name)"
    Φ = ANGLES == "golden" ? golden_angles(AMAX) : uniform_angles(AMAX); xf = collect(-1 .+ (0:P-1) ./ (P ÷ 2))
    img = imgfn(P); clean = aperture_sinogram(imgfn, rad2deg.(Φ), P; os=OS, radon=skt.radon)
    pmax = p_max_for(GRID, pname); pscaled = clean .* (pmax / maximum(clean))
    I0, σ = DoseGrid.resolve(GRID, lvl, pscaled, AMAX); λmed = DoseGrid.lambda_med(pscaled, I0)
    ns = noisy_sinogram(clean; I0=I0, σ=σ, p_max=pmax, rng=MersenneTwister(seed)); scale = ns.scale
    ray(j, i) = (i - 1) * P + j
    rays(angles, bins) = [ray(j, i) for i in angles for j in bins]            # sorted by (angle, bin)
    φall = repeat(Φ; inner=P); xall = repeat(xf; outer=AMAX); Nall = vec(ns.pseudo); Yall = vec(ns.y)
    angof(R) = (R .- 1) .÷ P .+ 1; detof(R) = (R .- 1) .% P .+ 1
    fitbins = 1:RATIO:P
    g = collect(-1 .+ (0:P÷2-1) ./ (P ÷ 4)); truth = img[1:2:end, 1:2:end]; disc = [hypot(zx, zy) < 1 for zy in g, zx in g]
    gr = zeros(size(truth)); for a in 2:size(truth, 1)-1, b in 2:size(truth, 2)-1
        gr[a, b] = hypot(truth[a+1, b] - truth[a-1, b], truth[a, b+1] - truth[a, b-1]); end
    thr = max(quantile(gr[disc], 0.9), 1e-6 * maximum(gr)); jump = disc .& (gr .> thr); edge = falses(size(truth))
    for a in axes(truth, 1), b in axes(truth, 2); jump[a, b] && (edge[max(1, a - 1):min(end, a + 1), max(1, b - 1):min(end, b + 1)] .= true); end
    edge .&= disc; smooth = disc .& .!edge
    render(st, γ) = render_rays(st.α, st.φ, st.x, γ, g, g) ./ scale
    rows = []; imgs = Dict{String,Matrix{Float64}}(); T = Dict{String,Float64}()
    function record(method, nr, angles, t, rec; note="")
        imgs[method] = rec
        r = (config=tag, phantom=pname, noise=lvl.name, I0=I0, share=lvl.share, sigma=σ, method=method, rays=nr, angles=angles, seconds=t,
             full=relerr(rec, truth, disc), edge=relerr(rec, truth, edge), smooth=relerr(rec, truth, smooth),
             (Symbol(k) => Float64(v) for (k, v) in hvs.metrics(truth, rec, disc) if k in ("psnr", "psnr_hvs", "uqi", "uqi_hvs"))..., note=note)
        push!(rows, r)
        progress(@sprintf("[%s] %-14s rays %6d angles %3d | %7.1f s | full %.4f edge %.4f smooth %.4f | PSNR-HVS %.2f UQI-HVS %.3f  %s",
                          tag, method, nr, angles, t, r.full, r.edge, r.smooth, r.psnr_hvs, r.uqi_hvs, note))
    end
    progress(@sprintf("[%s] I0=%g σ²=%.3g (share %.2f) p_max=%g; angles %d+%d·k ≤ %d; NMAX %d", tag, I0, σ^2, lvl.share, pmax, A0, BATCH, AMAX, NMAX))

    ## ---- stage 0: noise level from the pilot's raw data
    T["0 noise"] = @elapsed begin
        Ylog = -log.(max.(ns.pseudo[:, 1:A0], 1e-12) ./ I0)
        est = estimate_sigma2(Ylog, ns.pseudo[:, 1:A0]); σ2h = est.sigma2; ρ = weight_spread(ns.pseudo[:, 1:A0], σ2h)
    end
    shat = σ2h / (1 / λmed + σ2h)
    progress(@sprintf("[%s] stage 0: σ̂² = %.3g (true %.3g), share %.3f (true %.2f), slope %.2f, weight spread %.0f", tag, σ2h, σ^2, shat, lvl.share, est.slope, ρ))

    ## ---- stage 1: pilot fit, full surrogate search
    S = rays(1:A0, fitbins); folds = angle_folds(φall[S], K)
    T["1 pilot"] = @elapsed begin
        γp, ωp, info1 = tune_pwls(γ -> Matrix(gram(φall[S], xall[S], γ)), Nall[S], I0, σ2h, folds; γhi=LGCAP)
        st = KRState(gblock_for(γp), φall[S], xall[S], Nall[S], I0, ωp, σ2h; cap=NMAX); fit!(st)
    end
    record("pilot", nrays(st), A0, T["0 noise"] + T["1 pilot"], render(st, γp); note=@sprintf("γ=2^%.1f ω=2^%.1f", log2(γp), log2(ωp)))

    ## ---- stage 2: angle batches with the residual stopping rule
    acquired = A0; trace = [(angles=A0, frac=NaN, mean_r2=NaN, full=rows[end].full, rays=nrays(st))]; T["2 batches"] = 0.0
    while acquired < AMAX
        B = acquired+1:min(acquired + BATCH, AMAX); R = rays(B, 1:P); U = rays(B, fitbins)
        t = @elapsed begin
            bt = batch_test(st, φall[R], xall[R], Nall[R], angof(R), detof(R); halfw=SMOOTH * RATIO, Z=Z)
            extend!(st, φall[U], xall[U], Nall[U]); fit!(st)
        end
        T["2 batches"] += t; acquired = last(B)
        e = relerr(render(st, γp), truth, disc)
        push!(trace, (angles=acquired, frac=bt.frac, mean_r2=bt.mean_r2, full=e, rays=nrays(st)))
        progress(@sprintf("[%s]   batch → %3d angles: %.1f%% of the new rays significant (mean r² %.2f) → %s; error %.4f (%.0f s)",
                          tag, acquired, 100bt.frac, bt.mean_r2, bt.frac <= F0 ? "STOP" : "continue", e, t))
        bt.frac <= F0 && break
    end

    ## ---- stage 3: narrow re-tune on the base set
    n = nrays(st); fb = angle_folds(st.φ, K); φb, xb, Nb = copy(st.φ), copy(st.x), copy(st.N)
    T["3 base"] = @elapsed begin
        gfnb = γ -> Matrix(gram(φb, xb, γ))
        γb, ωb, info3 = tune_near_pwls(gfnb, Nb, I0, σ2h, fb, log2(γp), log2(ωp); W0=view(st.W, 1:n, 1:n), γhi=LGCAP)
        Dpol = Dict{Float64,Float64}()
        if POLISH
            lw, Dpol = polish_omega(γb == γp ? view(st.W, 1:n, 1:n) : gfnb(γb), Nb, I0, σ2h, fb, log2(ωb)); ωb = 2.0^lw
        end
        if γb == γp
            ωb != st.ω && set_omega!(st, ωb)
        else
            st = nothing; GC.gc(); st = KRState(gblock_for(γb), φb, xb, Nb, I0, ωb, σ2h; cap=NMAX)
        end
        fit!(st)
    end
    record("base", n, acquired, T["0 noise"] + T["1 pilot"] + T["2 batches"] + T["3 base"], render(st, γb);
           note=@sprintf("γ=2^%.1f ω=2^%.1f%s", log2(γb), log2(ωb), POLISH ? " (polished)" : ""))

    ## ---- stage 4: KR-Res on the stored bins
    cand = [ray(j, i) for i in 1:acquired for j in 1:P if (j - 1) % RATIO != 0]
    unused = trues(length(cand)); chosen = Int[]; budget = NMAX - n; perround = max(1, budget ÷ 4); rounds = []
    T["4 KR-Res"] = @elapsed for rd in 1:MAXROUNDS
        length(chosen) >= budget && break
        Uc = findall(unused); C = cand[Uc]
        bt = batch_test(st, φall[C], xall[C], Nall[C], angof(C), detof(C); halfw=SMOOTH * RATIO, Z=Z)
        sig = findall(bt.ratio .> 1)
        push!(rounds, (round=rd, mean_r2=bt.mean_r2, significant=length(sig)))
        progress(@sprintf("[%s]   KR-Res round %d: mean r² %.2f, %d significant", tag, rd, bt.mean_r2, length(sig)))
        isempty(sig) && break
        m = min(length(sig), perround, budget - length(chosen))
        pick = sort(Uc[sig[partialsortperm(bt.ratio[sig], 1:m; rev=true)]])
        unused[pick] .= false; append!(chosen, cand[pick])
        extend!(st, φall[cand[pick]], xall[cand[pick]], Nall[cand[pick]]); fit!(st)
    end
    ttot = sum(values(T))
    record("final", nrays(st), acquired, ttot, render(st, γb); note=@sprintf("KR-Res +%d rays in %d rounds", length(chosen), length(rounds)))
    st = nothing; GC.gc()

    ## ---- baselines on the same base set
    Sb = rays(1:acquired, fitbins); fbb = angle_folds(φall[Sb], K); gfn = γ -> Matrix(gram(φall[Sb], xall[Sb], γ))
    BASELINE && (t = @elapsed begin
        γy, νy, infoy = tune_gauss(gfn, Yall[Sb], fbb); αy = gauss_coefs(gfn(γy), Yall[Sb], νy)
    end)
    BASELINE && record("YunKR/base", length(Sb), acquired, t, render_rays(αy, φall[Sb], xall[Sb], γy, g, g) ./ scale;
           note=@sprintf("γ=2^%.1f ν=2^%.1f (full CV)", infoy.log2γ, infoy.log2ν))
    if COMPARE
        t = @elapsed begin
            γc, ωc, infoc = tune_pg(gfn, Nall[Sb], I0, σ2h, fbb)
            sc = KRState(gblock_for(γc), φall[Sb], xall[Sb], Nall[Sb], I0, ωc, σ2h); fit!(sc)
        end
        record("PG-KR-fullCV/base", length(Sb), acquired, t, render_rays(sc.α, sc.φ, sc.x, γc, g, g) ./ scale;
               note=@sprintf("γ=2^%.1f ω=2^%.1f (full CV)", infoc.log2γ, infoc.log2ω))
        sc = nothing; GC.gc()
    end
    progress(@sprintf("[%s] stage times: %s", tag, join([@sprintf("%s %.0f s", k, T[k]) for k in sort(collect(keys(T)))], ", ")))

    serialize(joinpath(OUT, "$(tag).jls"), (; tag, rows, imgs, truth, edge, disc, g, Φ, P, RATIO, A0, BATCH, AMAX, acquired, trace, rounds,
                                            chosen, cand, stage_seconds=T, noise=(; σ2=σ^2, σ2h, shat, share=lvl.share, slope=est.slope,
                                            u=est.u, V=est.V, ρ, λmed), tune=(; info1, info3, polish=Dpol), γp, ωp, γb, ωb, ANGLES, LGCAP))
    return rows
end

## ---------------------------------------------------------------- run
progress("start: P=$P M=$M A0=$A0 BATCH=$BATCH AMAX=$AMAX NMAX=$NMAX polish=$POLISH compare=$COMPARE baseline=$BASELINE angles=$ANGLES log2γcap=$LGCAP threads=$(Threads.nthreads()) smoke=$SMOKE filter=\"$FILTER\"")
allrows = []; csv = joinpath(OUT, "results$(isempty(FILTER) ? "" : "_" * FTAG).csv")
function write_csv(rows)
    open(csv, "w") do io
        cols = keys(rows[1]); println(io, join(cols, ","))
        for r in rows; println(io, join([replace(string(getfield(r, c)), "," => ";") for c in cols], ",")); end
    end
end
for lvl in sort(NOISE; by=l -> -(isnan(l.share) ? -1.0 : l.share)), (pname, imgfn) in IMGFN
    occursin(Regex(FILTER), "$(pname)_$(lvl.name)") || continue
    append!(allrows, run_config(pname, imgfn, lvl)); write_csv(allrows)
end
progress("ALL DONE -> $csv")
