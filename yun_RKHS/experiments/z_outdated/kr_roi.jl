### Region-of-interest refinement: extra detector samples where the image has the most detail ###
# Run from yun_RKHS:  julia --project=. -t 8 experiments/kr_roi.jl      (~45-90 min). Output: output/kr_roi/
#
# Phantom: ANALYTIC Shepp-Logan (exact image and exact line integrals at any resolution; KRRays.jl).
# 1. Base scan: M = 128 detectors × N = 64 random angles (NM = 8192). Good dose (I0 = 1e4, σ = 0.02) so that resolution,
#    not noise, is the limit. (γ, ω) by 3-fold hold-out-projection CV. The fit uses the known σ² = σ_true² = 4e-4:
#    with σ² = 0 at this dose the per-ray ridge 2ω/λ is ~1e-4·ω and the solve stalls (W is only numerically PSD).
# 2. Patches: local variance of the base reconstruction in 32×32-pixel windows (patch side 0.25 in disc units, i.e. 1/8 of
#    the diameter). Patch A = highest variance anywhere; patch B = highest variance with centre radius < 0.6 (interior detail).
# 3. Refined scan: for every angle, add detectors at 4× density (spacing 1/256) on the part of the detector line whose rays
#    cross a patch. Same angles; noise is drawn once for all rays, so the base data are a subset of the refined data.
# 4. Refit with the base (γ, ω) and render each patch at 1024 × 1024 for: truth, FBP from the base scan (its 128-pixel grid,
#    shown nearest-neighbour), KR from the base scan, KR from the refined scan. Also full-image errors on a 256 grid.

using LinearAlgebra, Random, Statistics, Printf, Dates
using CairoMakie
using PyCall
const ROOT = dirname(@__DIR__)
const SRC = joinpath(ROOT, "src")
const OUT = joinpath(ROOT, "output", "kr_roi"); mkpath(OUT)
const PROG = joinpath(OUT, "progress.txt")
progress(msg) = (open(io -> println(io, Dates.format(now(), "HH:MM:SS"), "  ", msg), PROG, "a"); nothing)
sys = pyimport("sys"); pushfirst!(PyVector(sys."path"), SRC)
fa = pyimport("fbp_advanced")
py"""
from skimage.transform import radon
"""
include(joinpath(SRC, "KernelTomoRecons.jl")); include(joinpath(SRC, "PhantomImage.jl"))
include(joinpath(SRC, "PoissonKR.jl")); include(joinpath(SRC, "NoiseGen.jl"))
include(joinpath(SRC, "KRRender.jl")); include(joinpath(SRC, "KRRays.jl"))
using .KernelTomoRecons, .MyPhantomTestImg, .PoissonKR, .NoiseGen, .KRRender, .KRRays
const KTR = KernelTomoRecons
gram(φ, x, γ) = gram_rays(φ, x, γ; gind=KTR.gind_ker, ginn=KTR.ginn_pr)

## ---------------------------------------------------------------- sanity checks
let Ms = 16, Φs = sort(rand(MersenneTwister(1), 5)) .* pi, γ = 2^6
    xs = [-1 + (j - 1) / div(Ms, 2) for j in 1:Ms]
    φr = repeat(Φs; inner=Ms); xr = repeat(xs; outer=length(Φs))
    e1 = maximum(abs, Matrix(gram(φr, xr, γ)) .- Matrix(thrd_gweight(Ms, Φs, γ)))
    α = randn(MersenneTwister(2), Ms * length(Φs)); grid = [-1 + (k - 1) / div(Ms, 2) for k in 1:Ms]
    e2 = maximum(abs, render_rays(α, φr, xr, γ, grid, grid) .- kr_render(α, Ms, Φs, γ, Ms))
    img = 10 .* MyPhantomTestImg.shepp_logan(64)
    e3 = maximum(abs, [sl_image(-1 + (k1 - 1) / 32, -1 + (k2 - 1) / 32) for k2 in 1:64, k1 in 1:64] .- img)
    progress(@sprintf("checks: gram_rays vs thrd_gweight %.1e | render_rays vs kr_render %.1e | sl_image vs shepp_logan %.1e", e1, e2, e3))
    (e1 < 1e-10 && e2 < 1e-8 && e3 < 1e-12) || error("sanity check failed")
    # analytic projection vs skimage radon of a fine pixel image (should agree up to discretization)
    Mf = 512; imf = 10 .* MyPhantomTestImg.shepp_logan(Mf); th = [0.0, 37.0, 101.0]
    rad = py"radon"(imf, th) ./ div(Mf, 2)
    an = [sl_projection(deg2rad(t), -1 + (j - 1) / div(Mf, 2)) for j in 1:Mf, t in th]
    progress(@sprintf("analytic vs skimage radon (512 px): rel. L2 diff %.3f", norm(an .- rad) / norm(rad)))
    norm(an .- rad) / norm(rad) < 0.1 || error("analytic projection convention does not match skimage radon")
end

## ---------------------------------------------------------------- base scan
M = 128; N = 64; I0 = 1e4; σ = 0.02; p_max = 5.0; K = 3; ratio = 4; patch_px = 32; Mout = 1024
γs = [2^8, 2^10, 2^12]; ωs = 2.0 .^ (-6:2:6)   # wide ω grid: CV tends to pick large ω (top edge of earlier grids)
Random.seed!(123); Φ = sort(rand(N)) .* pi
xs = [-1 + (j - 1) / div(M, 2) for j in 1:M]
φb = repeat(Φ; inner=M); xb = repeat(xs; outer=N)                 # ray order = column-major M×N, as in KernelTomoRecons
progress("start: base M=$M N=$N (NM=$(M*N)); threads=$(Threads.nthreads())")

## patch selection needs a base reconstruction first, but the refined rays must share the base noise -> generate noise
## for base rays now, and for extra rays later with an independent stream (rays are independent, so this is equivalent).
pb = [sl_projection(φb[r], xb[r]) for r in eachindex(φb)]
scale = p_max / maximum(pb)
function noisy(p_unscaled, seed)
    ns = noisy_sinogram(reshape(p_unscaled, :, 1); I0=I0, σ=σ, p_max=p_max * maximum(p_unscaled) / maximum(pb), rng=MersenneTwister(seed))
    return vec(ns.pseudo), vec(ns.y), ns.scale
end
Nb, yb, sb = noisy(pb, 11)
@assert isapprox(sb, scale; rtol=1e-12)

cvs = Dict{Int,Vector{Float64}}()
for γ in γs
    W = gram(φb, xb, γ)
    cvs[γ] = vec(cv_angle_pg(W, reshape(Nb, M, N), I0, ωs, [σ^2]; K=K))
    progress(@sprintf("CV γ=2^%d: %s", log2(γ), string(round.(cvs[γ]; digits=4))))
end
γ = argmin(g -> minimum(cvs[g]), γs); ω = ωs[argmin(cvs[γ])]
progress(@sprintf("chosen γ=2^%d ω=2^%d", log2(γ), log2(ω)))
Wb = gram(φb, xb, γ)
αb = poisson_coefs(reshape(Nb, :, 1), I0, Wb, ω; σ2=σ^2); Wb = nothing; GC.gc()
g256 = [-1 + (k - 1) / 128 for k in 1:256]
base256 = render_rays(αb, φb, xb, γ, g256, g256) ./ scale
truth256 = [sl_image(zx, zy) for zy in g256, zx in g256]
progress(@sprintf("base fit done; full-image rel. error (256 grid) %.4f", norm(base256 .- truth256) / norm(truth256)))

## ---------------------------------------------------------------- choose patches by local variance of the base reconstruction
side = patch_px / M                                    # 32 base pixels = 0.25 in disc units (1/8 of the diameter)
w = round(Int, side * 128)                             # = 32 pixels on the 256 grid
cands = []
for i0 in 1:8:(256-w+1), j0 in 1:8:(256-w+1)
    blk = base256[i0:i0+w-1, j0:j0+w-1]
    zc = (g256[j0] + side / 2, g256[i0] + side / 2)    # (zx, zy) centre
    all(hypot(g256[j], g256[i]) < 1 for i in (i0, i0 + w - 1), j in (j0, j0 + w - 1)) || continue
    push!(cands, (var(blk), zc))
end
sort!(cands; by=first, rev=true)
pA = cands[1][2]
pB = first(c for c in cands if hypot(c[2]...) < 0.6 && maximum(abs.(c[2] .- pA)) > side)[2]
patches = [("A_highest_variance", pA), ("B_interior_detail", pB)]
for (nm, (cx, cy)) in patches
    progress(@sprintf("patch %s: centre (%.3f, %.3f), side %.3f", nm, cx, cy, side))
end

## ---------------------------------------------------------------- refined ray set
fine = 2 / (M * ratio)                                 # 4x denser detector spacing
φe = Float64[]; xe = Float64[]
for φi in Φ
    c, s = cos(φi), sin(φi)
    keep = Set{Int}()
    for (_, (cx, cy)) in patches
        μs = [c * (cx + dx) - s * (cy + dy) for dx in (-side / 2, side / 2), dy in (-side / 2, side / 2)]
        lo, hi = minimum(μs), maximum(μs)
        for k in ceil(Int, (lo + 1) / fine):floor(Int, (hi + 1) / fine)
            k % ratio == 0 && continue                 # already a base detector
            abs(-1 + k * fine) < 1 && push!(keep, k)       # strictly inside the detector line (|x| < 1)
        end
    end
    for k in sort!(collect(keep)); push!(φe, φi); push!(xe, -1 + k * fine); end
end
pe = [sl_projection(φe[r], xe[r]) for r in eachindex(φe)]
Ne, ye, _ = noisy(pe, 12)
φr = vcat(φb, φe); xr = vcat(xb, xe); Nr = vcat(Nb, Ne)
progress("refined scan: $(length(φe)) extra rays -> NM = $(length(φr))")
t = @elapsed Wr = gram(φr, xr, γ)
progress(@sprintf("refined Gram built (%.0f s)", t))
t = @elapsed αr = poisson_coefs(reshape(Nr, :, 1), I0, Wr, ω; σ2=σ^2); Wr = nothing; GC.gc()
progress(@sprintf("refined fit done (%.0f s)", t))
ref256 = render_rays(αr, φr, xr, γ, g256, g256) ./ scale
progress(@sprintf("full-image rel. error (256 grid): base %.4f  refined %.4f", norm(base256 .- truth256) / norm(truth256), norm(ref256 .- truth256) / norm(truth256)))

## ---------------------------------------------------------------- FBP from the base scan (128 grid)
sino_pix = reshape(yb, M, N) ./ scale .* div(M, 2)
fbp_grid = vcat([("ramp", 1.0)], [("hann", c) for c in (0.5, 0.7, 1.0)], [("shepp-logan", 1.0)])
truth128 = [sl_image(-1 + (k1 - 1) / 64, -1 + (k2 - 1) / 64) for k2 in 1:M, k1 in 1:M]
fb = [fa.advanced_fbp(sino_pix, rad2deg.(Φ); window=wn, cutoff=c, angle_weights=true) for (wn, c) in fbp_grid]
fbp128 = fb[argmin([norm(f .- truth128) for f in fb])]
nn(A, Mgrid, zx, zy) = (k1 = clamp(round(Int, (zx + 1) * div(Mgrid, 2)) + 1, 1, Mgrid); k2 = clamp(round(Int, (zy + 1) * div(Mgrid, 2)) + 1, 1, Mgrid); A[k2, k1])

## ---------------------------------------------------------------- 1024 x 1024 patches
rows = []
for (nm, (cx, cy)) in patches
    zxs = range(cx - side / 2, cx + side / 2; length=Mout); zys = range(cy - side / 2, cy + side / 2; length=Mout)
    T = [sl_image(zx, zy) for zy in zys, zx in zxs]
    B = render_rays(αb, φb, xb, γ, zxs, zys) ./ scale
    R = render_rays(αr, φr, xr, γ, zxs, zys) ./ scale
    F = [nn(fbp128, M, zx, zy) for zy in zys, zx in zxs]
    e(A) = norm(A .- T) / norm(T)
    push!(rows, (patch=nm, cx=cx, cy=cy, fbp_base=e(F), kr_base=e(B), kr_refined=e(R)))
    progress(@sprintf("patch %s (1024^2): rel. error FBP(base) %.4f | KR(base) %.4f | KR(refined) %.4f", nm, e(F), e(B), e(R)))
    lim = (minimum(T), maximum(T))
    f = Figure(size=(2400, 680), fontsize=24)
    for (c, (ttl, A)) in enumerate((("truth (exact)", T), (@sprintf("FBP, base scan: %.3f", e(F)), F),
                                     (@sprintf("KR, base scan: %.3f", e(B)), B), (@sprintf("KR, refined scan: %.3f", e(R)), R)))
        ax = Axis(f[1, c], title=ttl, aspect=DataAspect(), yreversed=true); hidedecorations!(ax)
        heatmap!(ax, A', colormap=:greys, colorrange=lim)
    end
    save(joinpath(OUT, "patch_$(nm).png"), f)
end
# overview: base reconstruction with the patches outlined
f = Figure(size=(1500, 760), fontsize=22)
for (c, (ttl, A)) in enumerate((("truth", truth256), ("KR, refined scan (256 grid)", ref256)))
    ax = Axis(f[1, c], title=ttl, aspect=DataAspect(), yreversed=true); hidedecorations!(ax)
    heatmap!(ax, g256, g256, A', colormap=:greys)
    for (nm, (cx, cy)) in patches
        lines!(ax, [cx - side / 2, cx + side / 2, cx + side / 2, cx - side / 2, cx - side / 2],
               [cy - side / 2, cy - side / 2, cy + side / 2, cy + side / 2, cy - side / 2]; color=:red, linewidth=3)
    end
end
save(joinpath(OUT, "overview.png"), f)
open(joinpath(OUT, "results.csv"), "w") do io
    println(io, join(string.(keys(rows[1])), ","))
    for r in rows; println(io, join(string.(values(r)), ",")); end
end
progress("ALL DONE")
