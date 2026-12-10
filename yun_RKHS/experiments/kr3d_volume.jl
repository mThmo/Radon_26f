### Fine voxel volumes for the 3D renders (bd blkMgc-8eq). Refits KR and KR-PG with the tuned (γ, ν/ω) of experiments/kr3d.jl
# (same rays, phantom, noise seed) and evaluates f̂ on an NV³ grid (default 128). Writes, for writeup/figures/render3d.py:
#   output/kr3d/volume<NV>_<level>_{truth,KR,KR-PG}.f32   raw Float32, column-major [ix, iy, iz] on g = -1 + (2k-1)/NV
#   output/kr3d/coefs_<level>.jls                         α per method, so later renders need no refit
# Run from yun_RKHS:  julia --project=. -t 8 experiments/kr3d_volume.jl [level]     Env KR3D_DIRS / KR3D_DET as kr3d.jl, KR3D_VOX (128)
using LinearAlgebra, Random, Printf, Serialization
const ROOT = dirname(@__DIR__); const SRC = joinpath(ROOT, "src")
include(joinpath(SRC, "KR3D.jl")); include(joinpath(SRC, "NoiseGen.jl")); include(joinpath(SRC, "IncrementalKR.jl")); include(joinpath(SRC, "DoseGrid.jl"))
using .KR3D, .NoiseGen, .IncrementalKR, .DoseGrid

const D = parse(Int, get(ENV, "KR3D_DIRS", "20")); const PD = parse(Int, get(ENV, "KR3D_DET", "30"))
const NV = parse(Int, get(ENV, "KR3D_VOX", "128")); const LEVEL = isempty(ARGS) ? "lodopab_s0" : ARGS[1]
const OUT = joinpath(ROOT, "output", "kr3d")
best = deserialize(joinpath(OUT, "volumes_$LEVEL.jls"))["best"]          # tuned parameters from kr3d.jl

# same data as kr3d.jl
R = make_rays(fib_directions(D), PD); E = shepp3d(); clean = project_ellipsoids(E, R)
GRID = load_grid(); lvl = only(filter(l -> l.name == LEVEL, noise_levels(GRID, "benchmark"))); pmax = p_max_for(GRID, "shepp_logan")
I0, σ = DoseGrid.resolve(GRID, lvl, clean .* (pmax / maximum(clean)), D)
ns = noisy_sinogram(reshape(clean, :, 1); I0=I0, σ=σ, p_max=pmax, rng=MersenneTwister(1)); scale = ns.scale
Y = vec(ns.y); NS = vec(ns.pseudo)

g = collect(-1 .+ (2 .* (1:NV) .- 1) ./ NV); ball = [x^2 + y^2 + z^2 < 1 for x in g, y in g, z in g]
truth = voxelize(E, g); write(joinpath(OUT, "volume$(NV)_$(LEVEL)_truth.f32"), Float32.(truth))
coefs = Dict{String,Any}()
for m in ["KR", "KR-PG"]
    b = best[m]; t0 = time(); W = gram3d(R, 2.0^b.lg)
    α = m == "KR" ? gauss_coefs(W, Y, 2.0^b.lpar) : (st = KRState(W, NS, I0, 2.0^b.lpar, σ^2); fit!(st); copy(st.α))
    W = nothing; GC.gc(); coefs[m] = (; α, b.lg, b.lpar, scale)
    A = render3d(α, R, 2.0^b.lg, g) ./ scale
    write(joinpath(OUT, "volume$(NV)_$(LEVEL)_$m.f32"), Float32.(A))
    @printf("%-6s γ=2^%.1f  NRMSE on %d³: %.4f  (%.0f s)\n", m, b.lg, NV, norm((A .- truth)[ball]) / norm(truth[ball]), time() - t0)
end
serialize(joinpath(OUT, "coefs_$LEVEL.jls"), Dict("coefs" => coefs, "D" => D, "PD" => PD))
println("DONE")
