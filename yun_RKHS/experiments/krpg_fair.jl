### Fair KR-PG (σ² from the data, never from the simulator): final runs.  Generalizes krpg_sigma_free.jl.  (bd blkMgc-ga2)
# Env (besides those below): SF_RUN = source run folder under output/ (krpg_study_lowres | krpg_study), SF_OUT = output
# folder, SF_VARIANTS = comma list of sinogram,kr_res,poisson,grid,staged (default: sinogram, the headline method).
# Run from yun_RKHS after the low-resolution study:  julia --project=. -t 8 experiments/krpg_sigma_free.jl
# Env: SF_IMAGES (comma list), SF_LEVELS, SF_SEEDS ("1" or "1:2"), SF_DEADLINE ("HH:MM": start no new sample after it).
#
# Reuses the saved data of output/krpg_study_lowres (same rays, same noise draw, same folds and search as the study), so the
# study's FBP*, KR and KR-PG(true σ²) rows are directly comparable. Per sample, KR-PG is tuned and fitted with σ² from:
#   grid      joint CV over (γ, ω, σ²): σ² = κ·σ²_ref, κ ∈ {0, 1/8, 1/4, 1/2, 1, 2}, σ²_ref = e^{median object y}/I0 (the
#             Poisson variance of a typical ray, computed from the data); the CV score is the held-out Gaussian NLL, which
#             is comparable across σ² because of its ½log τ² term
#   kr_res    plug-in estimate from KR's own fit: E‖y − Wα̂‖² ≈ Σ_k τ_k² [(I−H)²]_kk (bias ignored), H = W(W+νI)⁻¹,
#             τ_k² = e^{v̂_k}/I0 + σ², solved for σ²
#   sinogram  plug-in estimate from second differences along the detector (experiments/sigma2_from_sinogram.py)
#   staged    γ from the kr_res run; then (ω, σ²) jointly by CV at that γ over the grid values and the kr_res value
# KR is rerun too: it reproduces the study (check) and fixes the image scale. Output: output/krpg_sigma_free/.
using LinearAlgebra, Statistics, Printf, Dates, PyCall
const ROOT = dirname(@__DIR__); const SRC = joinpath(ROOT, "src")
include(joinpath(SRC, "KR3D.jl")); include(joinpath(SRC, "KRPG.jl")); using .KRPG
np = pyimport("numpy"); sys = pyimport("sys"); pushfirst!(PyVector(sys."path"), SRC); hvs = pyimport("hvs_metrics")
const RUN = joinpath(ROOT, "output", get(ENV, "SF_RUN", "krpg_study_lowres")); const OUT = joinpath(ROOT, "output", get(ENV, "SF_OUT", "krpg_fair_lowres"))
const VARIANTS = split(get(ENV, "SF_VARIANTS", "sinogram"), ",")      # any of: sinogram, kr_res, poisson, grid, staged
mkpath(joinpath(OUT, "recon")); const CSV = joinpath(OUT, "results.csv"); const PROG = joinpath(OUT, "progress.txt")
progress(msg) = (open(io -> println(io, Dates.format(now(), "HH:MM:SS"), "  ", msg), PROG, "a"); println(msg); flush(stdout); nothing)
const IMAGES = split(get(ENV, "SF_IMAGES", "chest_bench,head_ct,abdomen_lodopab_100,amoeba,shepp_logan,chest_lodopab_10,apple_31101_214,chest_lodopab_45,cell"), ",")
const LEVELS = split(get(ENV, "SF_LEVELS", "lodopab_s0,lodopab_s30,ultra_low_s0,ultra_low_s30"), ",")
const SEEDS = let s = get(ENV, "SF_SEEDS", "1"); occursin(":", s) ? (parse(Int, split(s, ":")[1]):parse(Int, split(s, ":")[2])) : [parse(Int, s)] end
const DEADLINE = haskey(ENV, "SF_DEADLINE") ? DateTime(Dates.today(), Time(ENV["SF_DEADLINE"])) : typemax(DateTime)
const KAPPA = [0.0, 0.125, 0.25, 0.5, 1.0, 2.0]; const K = 3; const NG = 5

"σ² from second differences along the detector: median of d²/(Poisson part + 6σ²) equals the median of χ²₁."
function sigma2_sinogram(Y, N)
    d2 = (Y[3:end, :] .- 2 .* Y[2:end-1, :] .+ Y[1:end-2, :]) .^ 2
    inv = 1 ./ max.(N, 1.0); P = inv[1:end-2, :] .+ 4 .* inv[2:end-1, :] .+ inv[3:end, :]
    f(s2) = median(d2 ./ (P .+ 6s2)) - 0.454936423119572
    f(0.0) <= 0 && return 0.0
    lo, hi = 0.0, 10.0; for _ in 1:100; m = (lo + hi) / 2; f(m) > 0 ? (lo = m) : (hi = m); end
    return (lo + hi) / 2
end

"σ² from the residuals of the KR fit α = (W+νI)⁻¹y: Σ r_k² = Σ c_k (e^{v_k}/I0 + σ²), c_k = ν²[(W+νI)⁻²]_kk."
function sigma2_kr(W, y, ν, I0)
    B = inv(cholesky(Symmetric(W + ν * I))); α = B * y; v = W * α; r = y .- v
    c = ν^2 .* vec(sum(abs2, B; dims=2))
    return max(0.0, (sum(abs2, r) - sum(c .* exp.(v) ./ I0)) / sum(c))
end

meta = Dict{String,Tuple{Float64,Float64}}()               # tag => (I0, σ) of the study
for l in readlines(joinpath(RUN, "results.csv"))[2:end]
    c = split(l, ","); meta["$(c[1])_$(c[2])_seed$(c[8])"] = (parse(Float64, c[4]), parse(Float64, c[6]))
end
isfile(CSV) || open(io -> println(io, "image,level,seed,sigma2_true,variant,sigma2_used,log2gamma,log2omega,cv_score,nrmse,psnr_hvs,seconds"), CSV, "w")
done = Set(join(split(l, ",")[1:3], "|") for l in readlines(CSV)[2:end])
progress("start ($(join(VARIANTS, ","))) from $(basename(RUN)): $(length(IMAGES)) images × $(length(LEVELS)) levels × $(length(SEEDS)) seeds, threads $(Threads.nthreads())")
for seed in SEEDS, name in IMAGES, lvl in LEVELS
    tag = "$(name)_$(lvl)_seed$(seed)"; rdir = joinpath(RUN, "recon", tag)
    "$(name)|$(lvl)|$(seed)" in done && continue
    now() > DEADLINE && (progress("deadline reached: stopping"); break)
    (haskey(meta, tag) && isfile(joinpath(rdir, "KR.npy"))) || (progress("[$tag] no saved data: skipped"); continue)
    try
        I0, σ = meta[tag]; s2true = σ^2
        Y = Matrix{Float64}(np.load(joinpath(rdir, "sino_y.npy"))); Nc = Matrix{Float64}(np.load(joinpath(rdir, "sino_N.npy")))
        Φ = Vector{Float64}(np.load(joinpath(rdir, "angles_rad.npy"))); det = Vector{Float64}(np.load(joinpath(rdir, "detectors.npy")))
        truth = Matrix{Float64}(np.load(joinpath(rdir, "truth.npy"))); savedKR = Matrix{Float64}(np.load(joinpath(rdir, "KR.npy")))
        φ = repeat(Φ; inner=length(det)); x = repeat(det; outer=length(Φ)); y = vec(Y); N = vec(Nc)
        folds = angle_folds(φ, K); γmax = gamma_max(det[2] - det[1])
        n = size(truth, 1); g = collect(-1 .+ (0:n-1) ./ (n ÷ 2)); disc = [hypot(a, b) < 1 for b in g, a in g]
        cache = Dict{Float64,Matrix{Float64}}(); gramfn(γ) = get!(() -> gram(φ, x, γ), cache, γ)
        odir = joinpath(OUT, "recon", tag); mkpath(odir); rows = String[]; scale = Ref(NaN)
        function record(variant, s2u, lg, lω, score, α, t)
            rec = render(α, φ, x, 2.0^lg, g) ./ scale[]; np.save(joinpath(odir, "KR-PG_$variant.npy"), Float32.(rec))
            e = norm((rec .- truth)[disc]) / norm(truth[disc]); h = hvs.metrics(truth, rec, disc)
            push!(rows, join([name, lvl, seed, s2true, variant, s2u, lg, lω, score, e, h["psnr_hvs"], @sprintf("%.1f", t)], ","))
            progress(@sprintf("[%s] %-9s σ² %.5f (true %.5f)  log2γ %4.1f log2ω %5.1f  NRMSE %.4f  %4.0f s", tag, variant, s2u, s2true, lg, lω, e, t))
        end

        # KR (no σ² needed): reproduces the study and gives the image scale; its residuals give the kr_res estimate
        lgK, lνK, _ = tune(:kr, gramfn, y, folds, γmax; nγ=NG); αK = kr_fit(cache[2.0^lgK], y, 2.0^lνK)
        rawK = render(αK, φ, x, 2.0^lgK, g); scale[] = dot(rawK[disc], savedKR[disc]) / dot(savedKR[disc], savedKR[disc])
        progress(@sprintf("[%s] KR rerun: scale %.5f, mismatch with the study %.1e", tag, scale[], norm(rawK[disc] ./ scale[] .- savedKR[disc]) / norm(savedKR[disc])))
        need_kr = "kr_res" in VARIANTS || "staged" in VARIANTS
        s2kr = need_kr ? sigma2_kr(cache[2.0^lgK], y, 2.0^lνK, I0) : NaN; s2sino = sigma2_sinogram(Y, Nc)
        s2ref = exp(median(y[y .> 0.1 * maximum(y)])) / I0

        pgfit(s2, lg, lω) = pg_fit(cache[2.0^lg], N, I0, 2.0^lω, s2; y=y, solver=:pcg)
        function tuned(variant, s2)
            t = @elapsed (r = tune(:pg, gramfn, (; N, y, I0, σ2=s2), folds, γmax; nγ=NG); α = pgfit(s2, r[1], r[2]))
            record(variant, s2, r[1], r[2], r[3][r[1]][2], α, t); return r, t
        end
        # estimate σ² first, then tune (γ, ω) as in the study
        "sinogram" in VARIANTS && tuned("sinogram", s2sino)
        "poisson" in VARIANTS && tuned("poisson", 0.0)               # σ² = 0: pure Poisson model (KR-Poisson)
        rkr, tkr = need_kr ? tuned("kr_res", s2kr) : (nothing, 0.0)
        # joint CV over (γ, ω, σ²)
        if "grid" in VARIANTS
        best = (Inf, 0.0, 0.0, 0.0); tgrid = 0.0
        for κ in KAPPA
            s2 = κ * s2ref
            tgrid += @elapsed (r = tune(:pg, gramfn, (; N, y, I0, σ2=s2), folds, γmax; nγ=NG))
            sc = r[3][r[1]][2]; sc < best[1] && (best = (sc, s2, r[1], r[2]))
        end
        tgrid += @elapsed (α = pgfit(best[2], best[3], best[4])); record("grid", best[2], best[3], best[4], best[1], α, tgrid)
        end
        if "staged" in VARIANTS
        # staged: γ from the kr_res run, then (ω, σ²) at that γ
        lgS = rkr[1]; bestS = (rkr[3][lgS][2], s2kr, rkr[2]); W = cache[2.0^lgS]
        tS = tkr + @elapsed begin
            for s2 in KAPPA .* s2ref
                b, D = search_log2(xs -> cv_pg(W, N, y, I0, 2.0 .^ xs, s2, folds), [rkr[2] - 2, rkr[2], rkr[2] + 2]; step=2.0, lo=-20.0, hi=20.0)
                D[b] < bestS[1] && (bestS = (D[b], s2, b))
            end
            α = pgfit(bestS[2], lgS, bestS[3])
        end
        record("staged", bestS[2], lgS, bestS[3], bestS[1], α, tS)
        end
        open(io -> foreach(r -> println(io, r), rows), CSV, "a")
        empty!(cache); GC.gc()
    catch err
        progress("[$tag] FAILED: " * sprint(showerror, err)[1:min(end, 400)]); GC.gc()
    end
end
progress("ALL DONE")
