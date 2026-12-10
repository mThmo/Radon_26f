### Does the PWLS surrogate CV choose as well as the full KR-PG CV? (bd blkMgc-dc6.6.2) ###
# Run from yun_RKHS:  julia --project=. -t 8 experiments/surrogate_check.jl [filter]     Output: output/surrogate_check/
# Rebuilds EXACTLY the base scans of experiments/akr_benchmark.jl (same angles, noise seed, dose grid; 8192 rays) and tunes
# KR-PG (true σ²) with the surrogate search StagedKR.tune_pwls, then
#   PWLS-CV        : one full Fisher fit at the surrogate's (γ, ω)
#   PWLS-CV+polish : ω re-scored at ω·2^{±1/2} with the full CV (cv_pg), refit if it moved
# and compares chosen parameters, errors and times with the benchmark's full search (PG-KR/base, YunKR/base rows of
# output/akr_benchmark/results.csv). The truth is used for reporting only.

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
sys = pyimport("sys"); pushfirst!(PyVector(sys."path"), SRC)
skt = pyimport("skimage.transform"); hvs = pyimport("hvs_metrics")
include(joinpath(SRC, "KernelTomoRecons.jl")); include(joinpath(SRC, "PhantomImage.jl")); include(joinpath(SRC, "NoiseGen.jl"))
include(joinpath(SRC, "KRRays.jl")); include(joinpath(SRC, "IncrementalKR.jl")); include(joinpath(SRC, "DoseGrid.jl"))
include(joinpath(SRC, "StagedKR.jl"))
using .KernelTomoRecons, .MyPhantomTestImg, .NoiseGen, .KRRays, .IncrementalKR, .DoseGrid, .StagedKR
const KTR = KernelTomoRecons

const M, N, RATIO, K = 128, 64, 4, 3; const P = M * RATIO
const FILTER = isempty(ARGS) ? "" : ARGS[1]
const OUT = joinpath(ROOT, "output", "surrogate_check"); mkpath(OUT)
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
relerr(A, T, mask) = norm((A .- T)[mask]) / norm(T[mask])

# benchmark rows (full search) for comparison
bench = Dict{Tuple{String,String},Dict{String,String}}()
let f = joinpath(ROOT, "output", "akr_benchmark", "results.csv"), L = readlines(f), H = split(L[1], ",")
    for l in L[2:end]; v = split(l, ","); d = Dict(String(H[i]) => String(v[i]) for i in eachindex(H)); bench[(d["config"], d["method"])] = d; end
end
function lgw(note)
    m = match(r"γ=2\^([-\d.]+) [ων]=2\^([-\d.]+)", note)
    return parse(Float64, m[1]), parse(Float64, m[2])
end

rows = []
for lvl in sort(NOISE; by=l -> -l.share), (pname, img) in PHANTOMS
    tag = "$(pname)_$(lvl.name)"; occursin(FILTER, tag) || continue
    Φ = sort(rand(MersenneTwister(123), N)) .* pi; θdeg = rad2deg.(Φ); xf = collect(-1 .+ (0:P-1) ./ (P ÷ 2))
    clean = Matrix{Float64}(skt.radon(img, θdeg)) ./ (P ÷ 2)
    pmax = p_max_for(GRID, pname); I0, σ = DoseGrid.resolve(GRID, lvl, clean .* (pmax / maximum(clean)), N)
    ns = noisy_sinogram(clean; I0=I0, σ=σ, p_max=pmax, rng=MersenneTwister(1)); scale = ns.scale
    S = [(i - 1) * P + j for i in 1:N for j in 1:RATIO:P]
    φS = repeat(Φ; inner=P)[S]; xS = repeat(xf; outer=N)[S]; NS = vec(ns.pseudo)[S]; folds = angle_folds(φS, K)
    g = collect(-1 .+ (0:P÷2-1) ./ (P ÷ 4)); truth = img[1:2:end, 1:2:end]; disc = [hypot(zx, zy) < 1 for zy in g, zx in g]
    gr = zeros(size(truth)); for a in 2:size(truth, 1)-1, b in 2:size(truth, 2)-1
        gr[a, b] = hypot(truth[a+1, b] - truth[a-1, b], truth[a, b+1] - truth[a, b-1]); end
    thr = max(quantile(gr[disc], 0.9), 1e-6 * maximum(gr)); jump = disc .& (gr .> thr); edge = falses(size(truth))
    for a in axes(truth, 1), b in axes(truth, 2); jump[a, b] && (edge[max(1, a - 1):min(end, a + 1), max(1, b - 1):min(end, b + 1)] .= true); end
    edge .&= disc
    gfn = γ -> Matrix(gram(φS, xS, γ))
    bp = bench[(tag, "PG-KR/base")]; by = bench[(tag, "YunKR/base")]; lgb, lwb = lgw(bp["note"])
    function report(method, γ, ω, t, extra)
        st = KRState(gblock_for(γ), φS, xS, NS, I0, ω, σ^2); tf = @elapsed fit!(st)
        rec = render_rays(st.α, st.φ, st.x, γ, g, g) ./ scale
        m = hvs.metrics(truth, rec, disc)
        r = (config=tag, method=method, log2γ=log2(γ), log2ω=log2(ω), seconds=t + tf, full=relerr(rec, truth, disc), edge=relerr(rec, truth, edge),
             psnr_hvs=Float64(m["psnr_hvs"]), bench_log2γ=lgb, bench_log2ω=lwb, bench_full=parse(Float64, bp["full"]),
             bench_seconds=parse(Float64, bp["seconds"]), yun_seconds=parse(Float64, by["seconds"]), note=extra)
        push!(rows, r)
        progress(@sprintf("[%s] %-15s γ=2^%.1f ω=2^%.1f  %6.1f s | full %.4f (bench %.4f, γ=2^%.1f ω=2^%.1f, %5.0f s; Yun %4.0f s) | edge %.4f PSNR-HVS %.2f %s",
                          tag, method, r.log2γ, r.log2ω, r.seconds, r.full, r.bench_full, lgb, lwb, r.bench_seconds, r.yun_seconds, r.edge, r.psnr_hvs, extra))
        return r
    end
    t = @elapsed begin γ, ω, info = tune_pwls(gfn, NS, I0, σ^2, folds) end
    report("PWLS-CV", γ, ω, t, "")
    tp = @elapsed begin lwp, Dp = polish_omega(gfn(γ), NS, I0, σ^2, folds, log2(ω)) end
    report("PWLS-CV+polish", γ, 2.0^lwp, t + tp, @sprintf("polish %.1f s", tp))
    serialize(joinpath(OUT, "$(tag).jls"), (; tag, info, polish=Dp))
    open(joinpath(OUT, "results.csv"), "w") do io
        cols = keys(rows[1]); println(io, join(cols, ","))
        for r in rows; println(io, join([replace(string(getfield(r, c)), "," => ";") for c in cols], ",")); end
    end
end
progress("ALL DONE")
