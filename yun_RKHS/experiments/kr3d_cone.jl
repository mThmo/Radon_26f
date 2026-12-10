### Cone beam vs parallel beam for 3D KR / KR-PG: a light comparison (bd blkMgc-8eq).
# Same phantom, noise model, solvers and Gram code (src/KR3D.jl) for both; only the rays differ (src/ConeBeam3D.jl).
# Cone: source on a circle of radius 3 in z = 0 (circular orbit, the common clinical/CBCT trajectory), CONE3D_VIEWS views,
# P × P virtual detector. Parallel: fib_directions over the hemisphere, same P. One γ (the cap 1/(2Δ²)), ν / ω by CV.
# Run from yun_RKHS:  julia --project=. -t 8 experiments/kr3d_cone.jl      Output: output/kr3d_cone/
using LinearAlgebra, Random, Statistics, Printf, CairoMakie
const ROOT = dirname(@__DIR__); const SRC = joinpath(ROOT, "src")
include(joinpath(SRC, "KR3D.jl")); include(joinpath(SRC, "ConeBeam3D.jl")); include(joinpath(SRC, "NoiseGen.jl"))
include(joinpath(SRC, "IncrementalKR.jl")); include(joinpath(SRC, "DoseGrid.jl")); include(joinpath(@__DIR__, "panels.jl"))
using .KR3D, .ConeBeam3D, .NoiseGen, .IncrementalKR, .DoseGrid

const NVIEW = parse(Int, get(ENV, "CONE3D_VIEWS", "24")); const PD = parse(Int, get(ENV, "CONE3D_DET", "20"))
const NV = parse(Int, get(ENV, "CONE3D_VOX", "48")); const LEVEL = "lodopab_s0"
const OUT = joinpath(ROOT, "output", "kr3d_cone"); const FIG = joinpath(OUT, "figures"); mkpath(FIG)

E = shepp3d(); GRID = load_grid(); lvl = only(filter(l -> l.name == LEVEL, noise_levels(GRID, "benchmark")))
pmax = p_max_for(GRID, "shepp_logan")
g = collect(-1 .+ (2 .* (1:NV) .- 1) ./ NV); truth = voxelize(E, g); ball = [x^2 + y^2 + z^2 < 1 for x in g, y in g, z in g]
lg = floor(2 * log2(1 / (2 * (2 / PD)^2))) / 2

vols = Dict{String,Array{Float64,3}}(); rows = String[]
for (geom, R) in [("cone", cone_rays(NVIEW, PD)), ("parallel", make_rays(fib_directions(NVIEW), PD))]
    n = length(R); clean = project_ellipsoids(E, R)
    I0, σ = DoseGrid.resolve(GRID, lvl, clean .* (pmax / maximum(clean)), NVIEW)
    ns = noisy_sinogram(reshape(clean, :, 1); I0=I0, σ=σ, p_max=pmax, rng=MersenneTwister(1))
    Y = vec(ns.y); NS = vec(ns.pseudo); folds = angle_folds(Float64.(R.dir), 3)
    t0 = time(); W = gram3d(R, 2.0^lg); tg = time() - t0
    lν, _ = search_log2(xs -> cv_gauss(W, Y, 2.0 .^ xs, folds), [-8.0, -5.0, -2.0]; step=2.0, lo=-30, hi=10)
    lω, _ = search_log2(xs -> cv_pg(W, NS, I0, 2.0 .^ xs, σ^2, folds), [-1.0, 1.0, 3.0]; step=1.0, lo=-24, hi=24)
    αKR = gauss_coefs(W, Y, 2.0^lν); st = KRState(W, NS, I0, 2.0^lω, σ^2); fit!(st); αPG = copy(st.α); W = nothing; st = nothing; GC.gc()
    for (m, α) in [("KR", αKR), ("KR-PG", αPG)]
        A = render3d(α, R, 2.0^lg, g) ./ ns.scale; vols["$geom $m"] = A
        e = norm((A .- truth)[ball]) / norm(truth[ball])
        push!(rows, @sprintf("%s,%s,%d,%d,%d,%.1f,%.1f,%.4f,%.0f", geom, m, NVIEW, PD, n, lg, m == "KR" ? lν : lω, e, time() - t0))
        println(rows[end]); flush(stdout)
    end
end
open(joinpath(OUT, "results.csv"), "w") do io
    println(io, "geometry,method,views,detector,rays,log2gamma,log2par,nrmse,seconds"); foreach(r -> println(io, r), rows)
end

# figure: coronal slice y = 0 (shows the z-direction, where a circular cone-beam orbit loses data) and axial z = 0.5
mid = argmin(abs.(g)); up = argmin(abs.(g .- 0.5))
toimg(S) = reverse(permutedims(S); dims=1)
cols = [("truth", truth); [(k, vols[k]) for k in ["parallel KR", "parallel KR-PG", "cone KR", "cone KR-PG"]]]
sl = [("coronal y=0", A -> A[:, mid, :]), ("axial z=0.5", A -> A[:, :, up])]
pdir = panel_dir(FIG, "kr3d_cone_slices"); fig = Figure()
for (ri, (sname, f)) in enumerate(sl), (ci, (cname, V)) in enumerate(cols)
    mask = toimg(f(Float64.(ball))) .> 0.5; img = toimg(f(V))
    ax = Axis(fig[ri, ci]; aspect=DataAspect(), yreversed=true, title=ri == 1 ? cname : "", titlesize=12)
    heatmap!(ax, permutedims(ifelse.(mask, img, NaN)); colormap=:grays, colorrange=(0, 0.45), nan_color=:white)
    hidedecorations!(ax); hidespines!(ax); ci == 1 && Label(fig[ri, 0], sname; rotation=π / 2, tellheight=false, fontsize=11)
    save_panel(pdir, "$(cname)_$(sname)", img; mask=mask, colormap=:grays, colorrange=(0.0, 0.45))
end
for c in 1:5; colsize!(fig.layout, c, Fixed(150)); end; for r in 1:2; rowsize!(fig.layout, r, Fixed(150)); end
resize_to_layout!(fig); save(joinpath(FIG, "kr3d_cone_slices.png"), fig)
println("DONE")
