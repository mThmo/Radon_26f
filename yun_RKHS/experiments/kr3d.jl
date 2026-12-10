### Rudimentary 3D kernel reconstruction: KR (Yun & Panaretos) and KR-PG on a 3D Shepp-Logan head (bd blkMgc-8eq) ###
# Run from yun_RKHS:  julia --project=. -t 8 experiments/kr3d.jl [noise level, default lodopab_s0]      Output: output/kr3d/
# Parallel beam in 3D: D directions spread over the hemisphere (fib_directions), each with a P × P detector grid on [-1, 1]²
# (only detector points inside the unit disk give rays). Data: exact line integrals of the ellipsoid phantom, then Poisson +
# log-domain Gaussian noise from config/dose_grid.toml (NoiseGen, as in 2D). Gram matrix and reconstruction in closed form
# (src/KR3D.jl, tested in test/test_kr3d.jl). γ from a small grid up to the cap 1/(2Δ²); ν (KR) and ω (KR-PG) by CV that
# holds out whole directions. Truth only for reporting. Env: KR3D_DIRS (20), KR3D_DET (30), KR3D_VOX (64), KR3D_SMOKE=1.
using LinearAlgebra, Random, Statistics, Printf, Dates, Serialization, CairoMakie
const ROOT = dirname(@__DIR__); const SRC = joinpath(ROOT, "src")
include(joinpath(SRC, "KR3D.jl")); include(joinpath(SRC, "NoiseGen.jl")); include(joinpath(SRC, "IncrementalKR.jl"))
include(joinpath(SRC, "DoseGrid.jl")); include(joinpath(@__DIR__, "panels.jl"))
using .KR3D, .NoiseGen, .IncrementalKR, .DoseGrid

const SMOKE = get(ENV, "KR3D_SMOKE", "0") == "1"
const D = parse(Int, get(ENV, "KR3D_DIRS", SMOKE ? "8" : "20"))
const PD = parse(Int, get(ENV, "KR3D_DET", SMOKE ? "12" : "30"))
const NV = parse(Int, get(ENV, "KR3D_VOX", SMOKE ? "32" : "64"))
const K = 3
const LEVEL = isempty(ARGS) ? "lodopab_s0" : ARGS[1]
const OUT = joinpath(ROOT, "output", SMOKE ? "kr3d_smoke" : "kr3d"); const FIG = joinpath(OUT, "figures"); mkpath(FIG)
const PROG = joinpath(OUT, "progress.txt"); isfile(PROG) && rm(PROG)
progress(msg) = (open(io -> println(io, Dates.format(now(), "HH:MM:SS"), "  ", msg), PROG, "a"); println(msg); flush(stdout); nothing)
nrmse(A, T, m) = norm((A .- T)[m]) / norm(T[m])

## ---- geometry, phantom, data
R = make_rays(fib_directions(D), PD); n = length(R)
E = shepp3d(); clean = project_ellipsoids(E, R)
GRID = load_grid(); lvl = only(filter(l -> l.name == LEVEL, noise_levels(GRID, "benchmark")))
pmax = p_max_for(GRID, "shepp_logan")
I0, σ = DoseGrid.resolve(GRID, lvl, clean .* (pmax / maximum(clean)), D)
ns = noisy_sinogram(reshape(clean, :, 1); I0=I0, σ=σ, p_max=pmax, rng=MersenneTwister(1)); scale = ns.scale
Y = vec(ns.y); NS = vec(ns.pseudo); folds = angle_folds(Float64.(R.dir), K)
Δ = 2 / PD; lgcap = floor(2 * log2(1 / (2Δ^2))) / 2
LG = SMOKE ? [lgcap] : [lgcap - 2, lgcap - 1, lgcap]
progress(@sprintf("start: %d directions × %d² detector -> %d rays (Gram %.2f GB), level %s (I0 %.0f, σ %.3f), γ grid 2^%s, voxels %d³, threads %d",
                  D, PD, n, 8n^2 / 1e9, LEVEL, I0, σ, string(LG), NV, Threads.nthreads()))

## ---- tune: γ on the grid, ν / ω by direction-fold CV
best = Dict{String,Any}()
for lg in LG
    t0 = time(); W = gram3d(R, 2.0^lg); tg = time() - t0
    lν, Dg = search_log2(xs -> cv_gauss(W, Y, 2.0 .^ xs, folds), [-8.0, -5.0, -2.0]; step=2.0, lo=-30, hi=10)
    lω, Dp = search_log2(xs -> cv_pg(W, NS, I0, 2.0 .^ xs, σ^2, folds), [-3.0, -1.0, 1.0]; step=1.0, lo=-24, hi=24)
    progress(@sprintf("γ=2^%-4.1f Gram %.0f s | KR: ν=2^%-5.1f CV %.6f | KR-PG: ω=2^%-5.1f CV %.5f | %.0f s", lg, tg, lν, Dg[lν], lω, Dp[lω], time() - t0))
    (!haskey(best, "KR") || Dg[lν] < best["KR"].cv) && (best["KR"] = (; lg, lpar=lν, cv=Dg[lν]))
    (!haskey(best, "KR-PG") || Dp[lω] < best["KR-PG"].cv) && (best["KR-PG"] = (; lg, lpar=lω, cv=Dp[lω]))
    W = nothing; GC.gc()
end

## ---- final fits and volumes
g = collect(-1 .+ (2 .* (1:NV) .- 1) ./ NV); truth = voxelize(E, g); ball = [x^2 + y^2 + z^2 < 1 for x in g, y in g, z in g]
vol = Dict{String,Array{Float64,3}}(); rows = []
for m in ["KR", "KR-PG"]
    b = best[m]; t0 = time(); W = gram3d(R, 2.0^b.lg)
    if m == "KR"
        α = gauss_coefs(W, Y, 2.0^b.lpar)
    else
        st = KRState(W, NS, I0, 2.0^b.lpar, σ^2); fit!(st); α = copy(st.α); st = nothing
    end
    W = nothing; GC.gc(); tfit = time() - t0
    t0 = time(); A = render3d(α, R, 2.0^b.lg, g) ./ scale; trend = time() - t0
    vol[m] = A
    r = (method=m, log2γ=b.lg, log2par=b.lpar, cv=b.cv, nrmse=nrmse(A, truth, ball), fit_s=tfit, render_s=trend)
    push!(rows, r)
    progress(@sprintf("%-6s γ=2^%.1f %s=2^%.1f  NRMSE %.4f  (fit %.0f s, render %.0f s)", m, b.lg, m == "KR" ? "ν" : "ω", b.lpar, r.nrmse, tfit, trend))
end
open(joinpath(OUT, "results_$LEVEL.csv"), "w") do io
    println(io, "level,rays,directions,detector,", join(keys(rows[1]), ","))
    for r in rows; println(io, "$LEVEL,$n,$D,$PD,", join(values(r), ",")); end
end
serialize(joinpath(OUT, "volumes_$LEVEL.jls"), Dict("g" => g, "truth" => truth, "vol" => vol, "best" => best, "rows" => rows))

## ---- figure 1: three orthogonal slices (rows) × truth / KR / KR-PG / |error| (columns); every image also as a panel
mid = argmin(abs.(g))
slices = [("axial z=0", A -> A[:, :, mid]), ("coronal y=0", A -> A[:, mid, :]), ("sagittal x=0", A -> A[mid, :, :])]
toimg(S) = reverse(permutedims(S); dims=1)                   # S[horizontal, vertical] -> image rows top to bottom
inb = toimg(ball[:, :, mid])                                  # the three central slices of the ball are the same disk
cr = (0.0, 0.45); emax = 0.25
cols = [("truth", truth, :grays, cr), ("KR", vol["KR"], :grays, cr), ("KR-PG", vol["KR-PG"], :grays, cr),
        ("|error| KR", abs.(vol["KR"] .- truth), :inferno, (0.0, emax)), ("|error| KR-PG", abs.(vol["KR-PG"] .- truth), :inferno, (0.0, emax))]
pdir = panel_dir(FIG, "kr3d_slices_$LEVEL"); fig = Figure()
for (ri, (sname, sl)) in enumerate(slices), (ci, (cname, V, cmap, crange)) in enumerate(cols)
    img = toimg(sl(V))
    ax = Axis(fig[ri + 1, ci]; aspect=DataAspect(), yreversed=true, title=ri == 1 ? cname : "", titlesize=12)
    heatmap!(ax, permutedims(ifelse.(inb, img, NaN)); colormap=cmap, colorrange=crange, nan_color=:white); hidedecorations!(ax); hidespines!(ax)
    ci == 1 && Label(fig[ri + 1, 0], sname; rotation=π / 2, tellheight=false, fontsize=11)
    save_panel(pdir, "$(cname)_$(sname)", img; mask=inb, colormap=cmap, colorrange=crange)
end
r1, r2 = rows
Label(fig[1, :], @sprintf("3D Shepp-Logan, %s: %d directions × %d² detector (%d rays).  NRMSE: KR %.3f, KR-PG %.3f.  Grey scale %.2f-%.2f (truth range 0-1)",
                          LEVEL, D, PD, n, r1.nrmse, r2.nrmse, cr...); fontsize=13)
for c in 1:5; colsize!(fig.layout, c, Fixed(170)); end
for r in 2:4; rowsize!(fig.layout, r, Fixed(170)); end
rowgap!(fig.layout, 4); colgap!(fig.layout, 4); resize_to_layout!(fig)
save(joinpath(FIG, "kr3d_slices_$LEVEL.png"), fig)

## ---- figure 2: the data. Noisy projection images ("radiographs") of 4 directions; every image also as a panel
pdir2 = panel_dir(FIG, "kr3d_projections_$LEVEL"); fig2 = Figure()
gd = [-1 + (2k - 1) / PD for k in 1:PD]; pr = (0.0, maximum(Y))
for (c, d) in enumerate(round.(Int, range(1, D; length=4)))
    img = fill(NaN, PD, PD); idx = findall(==(d), R.dir)
    for k in idx
        i = argmin(abs.(gd .- R.x[2, k])); j = argmin(abs.(gd .- R.x[1, k])); img[PD + 1 - i, j] = Y[k]
    end
    u = fib_directions(D)[:, d]
    ax = Axis(fig2[1, c]; aspect=DataAspect(), yreversed=true, title=@sprintf("direction %d\nu = (%.2f, %.2f, %.2f)", d, u...), titlesize=11)
    heatmap!(ax, permutedims(img); colormap=:grays, colorrange=pr, nan_color=:white); hidedecorations!(ax); hidespines!(ax)
    save_panel(pdir2, "projection_direction_$d", img; mask=isfinite.(img), colormap=:grays, colorrange=pr)
end
Label(fig2[0, :], "Noisy line-integral data y = -log(N/I0) + ε, $LEVEL (one image per direction)"; fontsize=13)
for c in 1:4; colsize!(fig2.layout, c, Fixed(180)); end
rowsize!(fig2.layout, 1, Fixed(180))
resize_to_layout!(fig2); save(joinpath(FIG, "kr3d_projections_$LEVEL.png"), fig2)
progress("ALL DONE")
