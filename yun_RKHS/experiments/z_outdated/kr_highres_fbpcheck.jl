### FBP fairness check for kr_highres.jl: same images, angles and noise draws, extended (smoother) window grid ###
# Run from yun_RKHS: julia --project=. experiments/kr_highres_fbpcheck.jl   (~2 min). Appends to output/kr_highres/fbp_extended.csv
using LinearAlgebra, Random, Printf
using PyCall
py"""
import numpy as np
from skimage.transform import radon
from PIL import Image
def load(path, M):
    im = Image.open(path).convert('L'); w, h = im.size; s = max(w, h)
    sq = Image.new('L', (s, s), 0); sq.paste(im, ((s - w) // 2, (s - h) // 2))
    a = np.asarray(sq.resize((M, M), Image.BICUBIC), dtype=float) / 255.0
    a = np.clip(a, 0.0, 1.0)
    y, x = np.mgrid[:M, :M]; r = np.hypot(x - (M - 1) / 2, y - (M - 1) / 2)
    a[r > M / 2 - 1] = 0.0
    return a
"""
const ROOT = dirname(@__DIR__); const SRC = joinpath(ROOT, "src"); const OUT = joinpath(ROOT, "output", "kr_highres")
sys = pyimport("sys"); pushfirst!(PyVector(sys."path"), SRC); fa = pyimport("fbp_advanced")
include(joinpath(SRC, "NoiseGen.jl")); using .NoiseGen
M = 256; N = 64; h = div(M, 2); p_max = 5.0; σ = 0.1; I0s = [30.0, 300.0]
chest(cls) = first(sort(filter(f -> endswith(f, ".png"), readdir(joinpath(ROOT, "medicalData", "Data", "test", cls); join=true))))
images = ["chest_normal" => 10 .* Matrix{Float64}(py"load"(chest("normal"), M)),
          "chest_squamous" => 10 .* Matrix{Float64}(py"load"(chest("squamous.cell.carcinoma"), M))]
Random.seed!(123); ang = sort(rand(N)); ang_deg = 180.0 .* ang
relerr(img, rec) = norm(img .- rec) / norm(img)
draw(sino, name, I0, d) = noisy_sinogram(sino; I0=I0, σ=σ, p_max=p_max, rng=MersenneTwister(7000d + round(Int, I0) + sum(Int, codeunits(name))))
fbp(ns, w, c, sg) = fa.advanced_fbp((ns.y ./ ns.scale) .* h, ang_deg; window=w, cutoff=c, sigma=sg, angle_weights=true)
grid = vcat([("hann", c, 1.0) for c in (0.08, 0.1, 0.12, 0.15, 0.2, 0.25, 0.3, 0.5)],
            [("hamming", c, 1.0) for c in (0.1, 0.15, 0.2, 0.3)], [("gaussian", 1.0, s) for s in (2.0, 3.0, 4.0, 6.0, 8.0)])
open(joinpath(OUT, "fbp_extended.csv"), "w") do io
    println(io, "image,I0,window,cutoff,sigma,fbp_best_extended")
    for (name, img) in images, I0 in I0s
        sino = py"radon"(img, ang_deg) ./ h
        ns1 = draw(sino, name, I0, 1); ns2 = draw(sino, name, I0, 2)
        g = grid[argmin([relerr(img, fbp(ns1, w...)) for w in grid])]
        e = relerr(img, fbp(ns2, g...))
        @printf("%s I0=%g: best window %s c=%.2f σ=%.1f -> %.4f\n", name, I0, g[1], g[2], g[3], e)
        println(io, "$name,$I0,$(g[1]),$(g[2]),$(g[3]),$e")
    end
end
