### Dose-grid report: what each noise level of config/dose_grid.toml looks like on our phantoms (bd blkMgc-83s) ###
# Run from yun_RKHS:  julia --project=. experiments/dose_grid_report.jl [grid.toml]     Output: output/dose_grid_report/
# Same scan geometry and phantoms as experiments/akr_benchmark.jl (P = 512 fine detectors, 64 angles). Uses the [report]
# section of the grid. Per (phantom, level), from the TRUE rescaled line integrals and ONE noise draw:
#   I0_view, σ                 photons per bin per view actually simulated, and the model's log-domain σ
#   λ min / p5 / median        expected counts over rays through the object (p ≥ floor · p_max)
#   %λ<10, %zero               share of object rays that are photon-starved (λ < 10), and observed zero counts
#   share p5 / med / p95       Gaussian share σ²/(1/λ+σ²) at the dim (5% quantile of λ), median and bright (95%) object rays
#   sd(y-p) med                median over object rays of the log-domain noise sd sqrt(1/λ + σ²)
#   relerr y                   ‖y - p‖ / ‖p‖ over object rays (the raw data error before any reconstruction)
# Also writes one figure per phantom: the noisy log sinogram y at every dose (share 0.3 when listed, else the first share).

using Random, Statistics, Printf, PyCall, CairoMakie
const ROOT = dirname(@__DIR__); const SRC = joinpath(ROOT, "src")
include(joinpath(SRC, "PhantomImage.jl")); include(joinpath(SRC, "NoiseGen.jl")); include(joinpath(SRC, "DoseGrid.jl"))
using .MyPhantomTestImg, .NoiseGen, .DoseGrid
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
skt = pyimport("skimage.transform")

const P, N = 512, 64
const OUT = joinpath(ROOT, "output", "dose_grid_report"); mkpath(OUT)
grid = load_grid(isempty(ARGS) ? DEFAULT_GRID : ARGS[1])
chest(cls) = first(sort(filter(f -> endswith(f, ".png"), readdir(joinpath(ROOT, "medicalData", "Data", "test", cls); join=true))))
phantom(name) = name == "shepp_logan" ? 10 .* MyPhantomTestImg.shepp_logan(P) :
                name == "chest" ? 10 .* Matrix{Float64}(py"load"(chest("normal"), P)) : error("unknown phantom $name")

rng = MersenneTwister(123); θdeg = rad2deg.(sort(rand(rng, N)) .* pi)        # the benchmark's angles
levels = noise_levels(grid, "report"); floor_ = grid["scan"]["median_p_floor"]
rows = String[]; head = "phantom,level,dose,I0_nominal,I0_view,share_target,sigma,p_max,lam_min,lam_p5,lam_med,pct_lam_lt10,pct_zero,share_p5,share_med,share_p95,sd_med,relerr_y"
push!(rows, head)
println(@sprintf("dose_matching = %s; %d angles", grid["scan"]["dose_matching"], N))
for pname in grid["report"]["phantoms"]
    clean = Matrix{Float64}(skt.radon(phantom(pname), θdeg)) ./ (P ÷ 2)
    pmax = p_max_for(grid, pname); p = clean .* (pmax / maximum(clean)); obj = p .>= floor_ * pmax
    println("\n== $pname  (p_max = $pmax; $(sum(obj)) of $(length(p)) rays through the object)")
    println(@sprintf("%-16s %9s %8s %8s %8s %9s %6s %6s | %6s %6s %6s | %7s %7s", "level", "I0_view", "σ", "λ_min", "λ_p5",
                     "λ_med", "%λ<10", "%zero", "sh_p5", "sh_med", "sh_p95", "sd_med", "err_y"))
    figlv = Dict{String,Any}()
    for (k, l) in enumerate(levels)
        I0v, σ = DoseGrid.resolve(grid, l, p, N)
        ns = noisy_sinogram(clean; I0=I0v, σ=σ, p_max=pmax, rng=MersenneTwister(k))
        λ = I0v .* exp.(-ns.p[obj]); q = quantile(λ, [0.05, 0.5, 0.95])
        sh = gauss_share.(q, σ); sd = median(sqrt.(1 ./ λ .+ σ^2))
        pz = 100 * mean(ns.counts[obj] .== 0); ps = 100 * mean(λ .< 10)
        ey = sqrt(sum(abs2, ns.y[obj] .- ns.p[obj]) / sum(abs2, ns.p[obj]))
        println(@sprintf("%-16s %9.3g %8.4f %8.3g %8.3g %9.3g %6.1f %6.1f | %6.2f %6.2f %6.2f | %7.4f %7.4f", l.name, I0v, σ,
                         minimum(λ), q[1], q[2], ps, pz, sh..., sd, ey))
        push!(rows, join([pname, l.name, l.dose, l.I0, I0v, l.share, σ, pmax, minimum(λ), q..., ps, pz, sh..., sd, ey], ","))
        shares = grid["report"]["gauss_shares"]; s_fig = 0.3 in shares ? 0.3 : first(shares)
        (!DoseGrid.isfixed(l) && l.share == s_fig) && (figlv[l.dose] = (ns.y, I0v, σ))
    end
    doses = [d for d in grid["report"]["doses"] if haskey(figlv, d)]
    fig = Figure(size=(260 * (length(doses) + 1), 300))
    panels = [("true p (p_max = $pmax)", p); [(@sprintf("%s: I0 = %.3g, σ = %.3g", d, figlv[d][2], figlv[d][3]), figlv[d][1]) for d in doses]]
    for (i, (t, img)) in enumerate(panels)
        ax = Axis(fig[1, i]; title=t, titlesize=11, xlabel="angle", ylabel=i == 1 ? "detector" : "", yreversed=true)
        heatmap!(ax, permutedims(img); colormap=:grays, colorrange=(0, pmax)); hideydecorations!(ax; label=false)
    end
    save(joinpath(OUT, "sinograms_$(pname).png"), fig)
end
open(io -> foreach(r -> println(io, r), rows), joinpath(OUT, "dose_grid_report.csv"), "w")
println("\nwrote $(joinpath(OUT, "dose_grid_report.csv")) and sinograms_<phantom>.png")
