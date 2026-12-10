### How much does KR-PG lose when σ² is wrong?  (bd blkMgc-ga2)
# Run from yun_RKHS after the low-resolution study:  julia --project=. -t 8 experiments/krpg_sigma_sensitivity.jl
# For saved low-resolution samples (output/krpg_study_lowres/recon, seed 1, Gaussian share 0.3), rerun the full KR-PG
# tuning + fit with an assumed σ² = factor × true σ², and with the sinogram estimate of experiments/sigma2_from_sinogram.py
# (median of standardized squared second differences along the detector). factor 1 reproduces the study and fixes the
# image scale. Output: output/krpg_sigma_sensitivity/{results.csv, progress.txt}.
using LinearAlgebra, Statistics, Printf, Dates, PyCall
const ROOT = dirname(@__DIR__); const SRC = joinpath(ROOT, "src")
include(joinpath(SRC, "KR3D.jl")); include(joinpath(SRC, "KRPG.jl")); using .KRPG
np = pyimport("numpy")
const RUN = joinpath(ROOT, "output", "krpg_study_lowres"); const OUT = joinpath(ROOT, "output", "krpg_sigma_sensitivity"); mkpath(OUT)
const CSV = joinpath(OUT, "results.csv"); const PROG = joinpath(OUT, "progress.txt")
progress(msg) = (open(io -> println(io, Dates.format(now(), "HH:MM:SS"), "  ", msg), PROG, "a"); println(msg); flush(stdout); nothing)
const IMAGES = ["chest_bench", "head_ct", "abdomen_lodopab_100", "shepp_logan"]
const LEVELS = ["lodopab_s30", "ultra_low_s30"]
const FACTORS = [1.0, 0.0, 0.5, 2.0, 4.0]
const K = 3; const NG = 5

function sigma2_sinogram(Y, N)                        # robust second-difference estimate (detector × angle)
    d2 = (Y[3:end, :] .- 2 .* Y[2:end-1, :] .+ Y[1:end-2, :]) .^ 2
    inv = 1 ./ max.(N, 1.0); P = inv[1:end-2, :] .+ 4 .* inv[2:end-1, :] .+ inv[3:end, :]
    f(s2) = median(d2 ./ (P .+ 6s2)) - 0.454936423119572      # median of χ²₁
    f(0.0) <= 0 && return 0.0
    lo, hi = 0.0, 10.0
    for _ in 1:100; mid = (lo + hi) / 2; f(mid) > 0 ? (lo = mid) : (hi = mid); end
    return (lo + hi) / 2
end

meta = Dict{String,Tuple{Float64,Float64}}()          # tag => (I0, σ) from the study's results
for l in readlines(joinpath(RUN, "results.csv"))[2:end]
    c = split(l, ","); c[8] == "1" && (meta["$(c[1])_$(c[2])_seed1"] = (parse(Float64, c[4]), parse(Float64, c[6])))
end
isfile(CSV) || open(io -> println(io, "image,level,sigma2_true,variant,sigma2_used,nrmse,seconds,params"), CSV, "w")
progress("start: $(length(IMAGES)) images × $(length(LEVELS)) levels × $(length(FACTORS) + 1) variants, threads $(Threads.nthreads())")
for name in IMAGES, lvl in LEVELS
    tag = "$(name)_$(lvl)_seed1"; rdir = joinpath(RUN, "recon", tag)
    (haskey(meta, tag) && isfile(joinpath(rdir, "KR-PG.npy"))) || (progress("[$tag] missing: skipped"); continue)
    try
        I0, σ = meta[tag]; s2 = σ^2
        Y = Matrix{Float64}(np.load(joinpath(rdir, "sino_y.npy"))); Nc = Matrix{Float64}(np.load(joinpath(rdir, "sino_N.npy")))
        Φ = Vector{Float64}(np.load(joinpath(rdir, "angles_rad.npy"))); det = Vector{Float64}(np.load(joinpath(rdir, "detectors.npy")))
        truth = Matrix{Float64}(np.load(joinpath(rdir, "truth.npy"))); saved = Matrix{Float64}(np.load(joinpath(rdir, "KR-PG.npy")))
        Mdet = length(det); φ = repeat(Φ; inner=Mdet); x = repeat(det; outer=length(Φ)); y = vec(Y); N = vec(Nc)
        folds = angle_folds(φ, K); γmax = gamma_max(det[2] - det[1])
        n = size(truth, 1); g = collect(-1 .+ (0:n-1) ./ (n ÷ 2)); disc = [hypot(a, b) < 1 for b in g, a in g]
        cache = Dict{Float64,Matrix{Float64}}(); gramfn(γ) = get!(() -> gram(φ, x, γ), cache, γ)
        scale = NaN; s2est = sigma2_sinogram(Y, Nc)
        for (variant, s2u) in [[(@sprintf("x%g", f), f * s2) for f in FACTORS]; [("sinogram", s2est)]]
            t = @elapsed begin
                lg, lω, _ = tune(:pg, gramfn, (; N, y, I0, σ2=s2u), folds, γmax; nγ=NG)
                α = pg_fit(cache[2.0^lg], N, I0, 2.0^lω, s2u; y=y, solver=:pcg); raw = render(α, φ, x, 2.0^lg, g)
            end
            if variant == "x1"                          # same data, same settings as the study: recovers the image scale
                scale = dot(raw[disc], saved[disc]) / dot(saved[disc], saved[disc])     # least squares: raw ≈ scale·saved
                progress(@sprintf("[%s] scale %.5f (relative mismatch %.1e)", tag, scale, norm(raw[disc] ./ scale .- saved[disc]) / norm(saved[disc])))
            end
            rec = raw ./ scale; e = norm((rec .- truth)[disc]) / norm(truth[disc])
            open(io -> println(io, join([name, lvl, s2, variant, s2u, e, @sprintf("%.1f", t), @sprintf("log2γ=%.1f log2ω=%.1f", lg, lω)], ",")), CSV, "a")
            progress(@sprintf("[%s] %-9s σ² %.5f (true %.5f)  NRMSE %.4f  %4.0f s", tag, variant, s2u, s2, e, t))
        end
        empty!(cache); GC.gc()
    catch err
        progress("[$tag] FAILED: " * sprint(showerror, err)[1:min(end, 300)]); GC.gc()
    end
end
progress("ALL DONE")
