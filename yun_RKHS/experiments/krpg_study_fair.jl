### KR-PG vs KR (Yun & Panaretos) vs oracle-Wiener FBP over images × dose levels × noise draws, with src/KRPG.jl only.  (bd blkMgc-ga2)
# Run from yun_RKHS:   julia --project=. -t 8 experiments/krpg_study.jl
# Env:  KRPG_IMAGES  comma list of image names (default: all in data/study_images/manifest.csv, plus "chest_bench")
#       KRPG_LEVELS  comma list of dose-grid level names (default: the [benchmark] levels of config/dose_grid.toml)
#       KRPG_SEEDS   noise seeds, e.g. "1" or "1:3" (default 1)
#       KRPG_OUT     output folder name under output/ (default krpg_study);  KRPG_SMOKE=1: tiny problem
#       KRPG_M, KRPG_NA  detectors per angle and number of angles of the scan (default 128 and 64: 8192 rays)
#       KRPG_DEADLINE    "HH:MM": start no new sample after this time (today)
# Resumable: a sample (image, level, seed) already in results.csv is skipped; a sample that throws is logged and skipped.
#
# Protocol (the same for every sample; tuning never sees the truth except for the oracle FBP):
#   image P×P (P = 512) on the unit disc; 64 angles drawn once (fixed scanner geometry, seed 123), sinogram by skimage radon at
#   P detectors per angle; noise: counts ~ Poisson(I0 e^{-p}), y = -log(max(N,1)/I0) + ε, ε ~ N(0, σ²) (NoiseGen, dose grid);
#   rays = every 4th detector (128 per angle, 8192 rays, Δ = 1/64). KR and KR-PG: γ on the grid γmax·2^{0,-1,..,-4},
#   γmax = 1/(2Δ²), extended downwards while the widest is best; penalty by CV over 3 interleaved angle groups (KRPG.tune).
#   I0 is known to KR-PG; σ² is estimated from the sinogram (sigma2_sinogram), never read from the simulator. Times: `seconds` excludes building the Gram matrices (shared by KR and KR-PG),
#   `gram_seconds` is the time spent building them for that method's search.
#   FBP: best of the oracle-Wiener family (src/fbp_oracle.py), chosen with the true image.
# Outputs (output/<KRPG_OUT>/): results.csv (one row per sample × method), recon/<sample>/<method>.npy (Float32, image units),
#   recon/<sample>/sino_{y,N,p}.npy (data used: log data, (pseudo-)counts, noiseless p; detector × angle), cv.csv (all CV scores),
#   figures/<sample>.png, and every image also as a panel: figures/panels/<sample>/<panel>.png + scales.csv.
using LinearAlgebra, Random, Statistics, Printf, Dates, CairoMakie, PyCall
const ROOT = dirname(@__DIR__); const SRC = joinpath(ROOT, "src")
include(joinpath(SRC, "KR3D.jl")); include(joinpath(SRC, "KRPG.jl")); include(joinpath(SRC, "PhantomImage.jl"))
include(joinpath(SRC, "NoiseGen.jl")); include(joinpath(SRC, "DoseGrid.jl")); include(joinpath(@__DIR__, "panels.jl"))
using .KR3D, .KRPG, .MyPhantomTestImg, .NoiseGen, .DoseGrid
sys = pyimport("sys"); pushfirst!(PyVector(sys."path"), SRC)
fo = pyimport("fbp_oracle"); skt = pyimport("skimage.transform"); hvs = pyimport("hvs_metrics"); np = pyimport("numpy")
py"""
import numpy as np
from PIL import Image
def load_png(path, M):                     # as in akr_benchmark: grey, padded square, resized, zero outside the disc
    im = Image.open(path).convert('L'); w, h = im.size; s = max(w, h)
    sq = Image.new('L', (s, s), 0); sq.paste(im, ((s - w) // 2, (s - h) // 2))
    a = np.asarray(sq.resize((M, M), Image.BILINEAR), dtype=float) / 255.0
    return a
def load_npy(path, M):                     # float image in [0, 1], square
    a = np.load(path).astype(float)
    return np.asarray(Image.fromarray(a.astype(np.float32)).resize((M, M), Image.BILINEAR), dtype=float)
"""

const SMOKE = get(ENV, "KRPG_SMOKE", "0") == "1"
const M = SMOKE ? 32 : parse(Int, get(ENV, "KRPG_M", "128"))     # detectors per angle in the scan
const NA = SMOKE ? 16 : parse(Int, get(ENV, "KRPG_NA", "64"))     # angles
const P = SMOKE ? 128 : 512; const RATIO = P ÷ M; const K = 3; const NG = 5   # phantom P×P; scan uses every RATIO-th detector
const DEADLINE = haskey(ENV, "KRPG_DEADLINE") ? DateTime(Dates.today(), Time(ENV["KRPG_DEADLINE"])) : typemax(DateTime)
const OUT = joinpath(ROOT, "output", get(ENV, "KRPG_OUT", SMOKE ? "krpg_study_smoke" : "krpg_study"))
const FIG = joinpath(OUT, "figures"); mkpath(FIG); mkpath(joinpath(OUT, "recon"))
const CSV = joinpath(OUT, "results.csv"); const PROG = joinpath(OUT, "progress.txt")
progress(msg) = (open(io -> println(io, Dates.format(now(), "HH:MM:SS"), "  ", msg), PROG, "a"); println(msg); flush(stdout); nothing)
const GRID = load_grid()
const FBP_WIN = [("ramp", 1.0), ("hann", 1.0), ("hann", 0.7), ("hann", 0.5), ("hann", 0.35)]

# ---------------------------------------------------------------- images: name => (loader, p_max)
function image_list()
    L = Dict{String,Tuple{Function,Float64}}()
    bench = first(sort(filter(f -> endswith(f, ".png"), readdir(joinpath(ROOT, "medicalData", "Data", "test", "normal"); join=true))))
    L["chest_bench"] = (() -> py"load_png"(bench, P), p_max_for(GRID, "chest"))            # the image of akr_benchmark
    L["shepp_logan"] = (() -> MyPhantomTestImg.shepp_logan(P), p_max_for(GRID, "shepp_logan"))
    man = joinpath(ROOT, "..", "data", "study_images", "manifest.csv")
    if isfile(man)
        for l in readlines(man)[2:end]
            name, file, pm = split(l, ",")
            L[name] = (() -> py"load_npy"(joinpath(dirname(man), file), P), parse(Float64, pm))
        end
    end
    return L
end

# ---------------------------------------------------------------- one sample
# σ² estimated from the sinogram (same function as in krpg_fair.jl); KR-PG never sees the simulator's σ
function sigma2_sinogram(Y, N)
    d2 = (Y[3:end, :] .- 2 .* Y[2:end-1, :] .+ Y[1:end-2, :]) .^ 2
    inv = 1 ./ max.(N, 1.0); P = inv[1:end-2, :] .+ 4 .* inv[2:end-1, :] .+ inv[3:end, :]
    f(s2) = median(d2 ./ (P .+ 6s2)) - 0.454936423119572
    f(0.0) <= 0 && return 0.0
    lo, hi = 0.0, 10.0; for _ in 1:100; m = (lo + hi) / 2; f(m) > 0 ? (lo = m) : (hi = m); end
    return (lo + hi) / 2
end

function run_sample(name, loader, pmax, lvl, seed)
    tag = "$(name)_$(lvl.name)_seed$(seed)"
    img = 10 .* Matrix{Float64}(loader())                        # image units: max ≈ 10 (as akr_benchmark)
    yy = [hypot(c - (P - 1) / 2, r - (P - 1) / 2) for r in 0:P-1, c in 0:P-1]; img[yy .> P / 2 - 1] .= 0
    Φ = sort(rand(MersenneTwister(123), NA)) .* π; θdeg = rad2deg.(Φ)
    xf = collect(-1 .+ (0:P-1) ./ (P ÷ 2))
    clean = Matrix{Float64}(skt.radon(img, θdeg)) ./ (P ÷ 2)
    I0, σ = DoseGrid.resolve(GRID, lvl, clean .* (pmax / maximum(clean)), NA)
    ns = noisy_sinogram(clean; I0=I0, σ=σ, p_max=pmax, rng=MersenneTwister(seed))
    js = 1:RATIO:P; Y = ns.y[js, :]; Nc = ns.pseudo[js, :]; ptrue = ns.p[js, :]; scale = ns.scale
    φ = repeat(Φ; inner=length(js)); x = repeat(xf[js]; outer=NA); y = vec(Y); N = vec(Nc)
    folds = angle_folds(φ, K); Δ = xf[js[2]] - xf[js[1]]; γmax = gamma_max(Δ)
    g = collect(-1 .+ (0:P÷2-1) ./ (P ÷ 4)); truth = img[1:2:end, 1:2:end]
    disc = [hypot(zx, zy) < 1 for zy in g, zx in g]
    # edge / smooth regions (as akr_benchmark): 3×3 dilation of the strongest 10% of true gradients
    gr = zeros(size(truth)); for a in 2:size(truth, 1)-1, b in 2:size(truth, 2)-1
        gr[a, b] = hypot(truth[a+1, b] - truth[a-1, b], truth[a, b+1] - truth[a, b-1]); end
    thr = max(quantile(gr[disc], 0.9), 1e-6 * maximum(gr)); jump = disc .& (gr .> thr); edge = falses(size(truth))
    for a in axes(truth, 1), b in axes(truth, 2); jump[a, b] && (edge[max(1, a - 1):min(end, a + 1), max(1, b - 1):min(end, b + 1)] .= true); end
    edge .&= disc; smooth = disc .& .!edge
    nrm(A, m) = norm((A .- truth)[m]) / norm(truth[m])
    rows = String[]; recs = Dict{String,Matrix{Float64}}()
    function record(method, t, rec, par; gt=0.0)
        recs[method] = rec; h = hvs.metrics(truth, rec, disc)
        push!(rows, join([name, lvl.name, lvl.dose, I0, lvl.share, σ, pmax, seed, method, length(y), @sprintf("%.1f", t), @sprintf("%.1f", gt),
                          nrm(rec, disc), nrm(rec, edge), nrm(rec, smooth), h["psnr"], h["psnr_hvs"], h["uqi"], h["uqi_hvs"], par], ","))
        progress(@sprintf("[%s] %-6s %6.0f s (+Gram %3.0f s)  NRMSE %.4f (edge %.4f, smooth %.4f)  PSNR-HVS %.2f  %s", tag, method, t, gt,
                          nrm(rec, disc), nrm(rec, edge), nrm(rec, smooth), h["psnr_hvs"], par))
    end
    progress(@sprintf("[%s] I0 %.0f, σ %.4f, p_max %g, %d rays, γmax 2^%.1f", tag, I0, σ, pmax, length(y), log2(γmax)))

    # FBP oracle (the true image picks the best filter)
    hh = length(js) ÷ 2; vtrue = (1 ./ (I0 .* exp.(-ptrue)) .+ σ^2)
    yF = Y ./ scale .* hh; cF = ptrue ./ scale .* hh; vF = vtrue ./ scale^2 .* hh^2
    t = @elapsed begin
        c = Dict{String,Matrix{Float64}}("spectral" => fo.oracle_wiener_fbp(yF, cF, vF, θdeg, g))
        for wl in (3, 5, 9)
            yl = fo.oracle_local_wiener(yF, cF, vF, wl)
            for (wn, co) in FBP_WIN; c["local$(wl)+$(wn)$(co)"] = fo.window_fbp(yl, θdeg, g; window=wn, cutoff=co); end
        end
        for (wn, co) in FBP_WIN; c["$(wn)$(co)"] = fo.window_fbp(yF, θdeg, g; window=wn, cutoff=co); end
        best = argmin(k -> nrm(c[k], disc), collect(keys(c)))
    end
    record("FBP", t, c[best], "filter=$best")

    # KR and KR-PG: one Gram matrix per γ, shared by both searches
    cache = Dict{Float64,Matrix{Float64}}(); tg = Ref(0.0); cvrows = String[]
    gramfn(γ) = get!(() -> (tg[] += @elapsed(W = gram(φ, x, γ)); W), cache, γ)
    cvlog(m, info) = for (l, (_, _, D)) in info, (q, sc) in D; push!(cvrows, "$m,$l,$q,$sc"); end
    t = @elapsed begin
        lg, lν, info = tune(:kr, gramfn, y, folds, γmax; nγ=NG)
        α = kr_fit(cache[2.0^lg], y, 2.0^lν); rec = render(α, φ, x, 2.0^lg, g) ./ scale
    end
    cvlog("KR", info); record("KR", t - tg[], rec, @sprintf("log2γ=%.1f log2ν=%.1f", lg, lν); gt=tg[]); tg[] = 0.0
    t = @elapsed begin
        s2hat = sigma2_sinogram(Y, Nc)
        lg, lω, info = tune(:pg, gramfn, (; N, y, I0, σ2=s2hat), folds, γmax; nγ=NG)
        α = pg_fit(cache[2.0^lg], N, I0, 2.0^lω, s2hat; y=y, solver=:pcg); rec = render(α, φ, x, 2.0^lg, g) ./ scale
    end
    cvlog("KR-PG", info); record("KR-PG", t - tg[], rec, @sprintf("log2γ=%.1f log2ω=%.1f", lg, lω); gt=tg[])
    empty!(cache); GC.gc()

    # save: raw reconstructions, figure, panels
    rdir = joinpath(OUT, "recon", tag); mkpath(rdir)
    np.save(joinpath(rdir, "truth.npy"), Float32.(truth))
    np.save(joinpath(rdir, "sino_y.npy"), Y); np.save(joinpath(rdir, "sino_N.npy"), Nc); np.save(joinpath(rdir, "sino_p.npy"), ptrue)
    np.save(joinpath(rdir, "angles_rad.npy"), Φ); np.save(joinpath(rdir, "detectors.npy"), xf[js])
    open(io -> (println(io, "method,log2gamma,log2penalty,cv_score"); foreach(r -> println(io, r), cvrows)), joinpath(rdir, "cv.csv"), "w")
    for (m, A) in recs; np.save(joinpath(rdir, "$m.npy"), Float32.(A)); end
    hi = maximum(truth); emax = 0.25 * hi
    cols = [("truth", truth); [(m, recs[m]) for m in ("FBP", "KR", "KR-PG")]]
    pdir = panel_dir(FIG, tag); fig = Figure(); err = Dict(m => abs.(recs[m] .- truth) for m in ("FBP", "KR", "KR-PG"))
    for (ci, (cname, A)) in enumerate(cols)
        ax = Axis(fig[1, ci]; aspect=DataAspect(), yreversed=true, title=cname == "truth" ? "truth" :
                  @sprintf("%s  NRMSE %.3f", cname, nrm(A, disc)), titlesize=12)
        heatmap!(ax, permutedims(ifelse.(disc, A, NaN)); colormap=:grays, colorrange=(0, hi), nan_color=:white)
        hidedecorations!(ax); hidespines!(ax); save_panel(pdir, cname, A; mask=disc, colormap=:grays, colorrange=(0.0, hi))
        cname == "truth" && continue
        ax2 = Axis(fig[2, ci]; aspect=DataAspect(), yreversed=true)
        heatmap!(ax2, permutedims(ifelse.(disc, err[cname], NaN)); colormap=:inferno, colorrange=(0, emax), nan_color=:white)
        hidedecorations!(ax2); hidespines!(ax2); save_panel(pdir, "error_$cname", err[cname]; mask=disc, colormap=:inferno, colorrange=(0.0, emax))
    end
    Label(fig[0, :], @sprintf("%s, %s (I0 %.0f, σ %.3f), noise seed %d: %d rays", name, lvl.name, I0, σ, seed, length(y)); fontsize=13)
    Label(fig[2, 1], "|error|\n(0 to $(round(emax; digits=2)))"; tellwidth=false, fontsize=11)
    for c in 1:4; colsize!(fig.layout, c, Fixed(220)); end; for r in 1:2; rowsize!(fig.layout, r, Fixed(220)); end
    resize_to_layout!(fig); save(joinpath(FIG, "$tag.png"), fig)
    return rows
end

# ---------------------------------------------------------------- main
imgs = image_list()
const ORDER = ["chest_bench", "head_ct", "abdomen_lodopab_100", "amoeba", "shepp_logan", "chest_lodopab_10",
               "apple_31101_214", "chest_lodopab_45", "cell"]          # varied first, so a partial run is still balanced
names = haskey(ENV, "KRPG_IMAGES") ? split(ENV["KRPG_IMAGES"], ",") :
        [filter(in(keys(imgs)), ORDER); sort(setdiff(collect(keys(imgs)), ORDER))]
levels = noise_levels(GRID, "benchmark")
haskey(ENV, "KRPG_LEVELS") && (levels = filter(l -> l.name in split(ENV["KRPG_LEVELS"], ","), levels))
seeds = let s = get(ENV, "KRPG_SEEDS", "1"); occursin(":", s) ? (parse(Int, split(s, ":")[1]):parse(Int, split(s, ":")[2])) : [parse(Int, s)] end
isfile(CSV) || open(io -> println(io, "image,level,dose,I0,share,sigma,p_max,seed,method,rays,seconds,gram_seconds,nrmse,nrmse_edge,nrmse_smooth,psnr,psnr_hvs,uqi,uqi_hvs,params"), CSV, "w")
done = Set(join(split(l, ",")[[1, 2, 8]], "|") for l in readlines(CSV)[2:end])
progress("start: $(length(names)) images × $(length(levels)) levels × $(length(seeds)) seeds, threads $(Threads.nthreads())")
for seed in seeds, name in names, lvl in levels       # seed outermost: every sample gets a first draw before any a second
    key = "$(name)|$(lvl.name)|$(seed)"; key in done && continue
    now() > DEADLINE && (progress("deadline $(ENV["KRPG_DEADLINE"]) reached: stopping"); break)
    loader, pmax = imgs[name]
    try
        rows = run_sample(name, loader, pmax, lvl, seed)
        open(io -> foreach(r -> println(io, r), rows), CSV, "a")
    catch e
        progress("[$(name)_$(lvl.name)_seed$(seed)] FAILED: " * sprint(showerror, e)[1:min(end, 300)]); GC.gc()
    end
end
progress("ALL DONE")
