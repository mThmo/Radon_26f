### Adaptive ray selection for KR: residual-driven vs model-driven refinement (extends experiments/kr_roi.jl, unchanged) ###
# Run from yun_RKHS:  julia --project=. -t 8 experiments/kr_roi_residual.jl          Output: output/kr_roi_residual/
# Smoke test:         KR_ROI_SMOKE=1 julia --project=. -t 8 experiments/kr_roi_residual.jl     (tiny sizes, ~1 min)
# (output/kr_roi_residual/v1_direct_solver/ holds the first version: 2 rounds, direct re-solves, same base scan.)
#
# Setting (bd blkMgc-dc6). A FULL fine scan is measured and stored (4x detector density at every angle). KR is fitted on a
# coarse subset (the base scan of kr_roi.jl, same seeds), with (γ, ω) chosen by hold-out-projection CV on that subset ONLY.
# Rays are then added in ROUNDS rounds, always refitting with the SAME (γ, ω, σ²). The ω penalty is minus a log-prior and σ²
# is a detector property, so neither should depend on how many rays are used. Selection rules, all with the same budget:
#   variance : kr_roi.jl's rule (every fine ray crossing the two highest-local-variance patches of the base image)
#   random   : uniformly random fine rays
#   residual : DATA-driven. Predict every stored-but-unused ray from the current fit, p̃_t = W[t,S] α (no solve), and score
#              r_t² = (p̂_t - p̃_t)² / ṽ_t,  ṽ_t = e^{p̃_t}/I0 + σ²   (≈ 1 where the fit is already right),
#              smoothed along the detector (single residuals are noisy). Needs the measurements of candidate rays.
#   postvar  : MODEL-driven (needs no data at candidate rays, so it also applies to scanning adaptively, i.e. physically
#              measuring only the selected rays). Score = information gain ½ log(1 + Var(p_t | data)/ṽ_t), with the
#              posterior variance of the Gaussian-prior (Laplace/PWLS) approximation, Var = (W_tt - ‖L⁻¹W[S,t]‖²)/2ω.
# Linear algebra: src/IncrementalKR.jl. The PWLS factor chol(W + 2ωV₀) is extended by bordering when rays are added
# (old blocks untouched), and each Fisher-scoring step is solved by CG preconditioned with that factor. Every method starts
# from the same base factor (truncate!), and one refit is repeated with the reference solver PoissonKR.poisson_coefs
# as a check and for timing.

using LinearAlgebra, Random, Statistics, Printf, Dates, Serialization
using CairoMakie
const ROOT = dirname(@__DIR__)
const SRC = joinpath(ROOT, "src")
const SMOKE = get(ENV, "KR_ROI_SMOKE", "0") == "1"
const OUT = joinpath(ROOT, "output", SMOKE ? "kr_roi_residual_smoke" : "kr_roi_residual"); mkpath(OUT)
const PROG = joinpath(OUT, "progress.txt"); isfile(PROG) && rm(PROG)
progress(msg) = (open(io -> println(io, Dates.format(now(), "HH:MM:SS"), "  ", msg), PROG, "a"); println(msg); flush(stdout); nothing)
include(joinpath(SRC, "KernelTomoRecons.jl")); include(joinpath(SRC, "PoissonKR.jl")); include(joinpath(SRC, "NoiseGen.jl"))
include(joinpath(SRC, "KRRays.jl")); include(joinpath(SRC, "IncrementalKR.jl"))
using .KernelTomoRecons, .PoissonKR, .NoiseGen, .KRRays, .IncrementalKR
const KTR = KernelTomoRecons

## ---------------------------------------------------------------- settings (base scan identical to kr_roi.jl)
if SMOKE
    M = 32; N = 16; γs = [2^8]; ωs = 2.0 .^ (-2:2:2); Mpatch = 64
else
    M = 128; N = 64; γs = [2^8, 2^10, 2^12]; ωs = 2.0 .^ (-6:2:6); Mpatch = 512
end
I0 = 1e4; σ = 0.02; p_max = 5.0; K = 3; ratio = 4; patch_px = M ÷ 4
ROUNDS = 4; SMOOTH = 2                                  # selection rounds; smoothing half-width in BASE detector spacings
Random.seed!(123); Φ = sort(rand(N)) .* pi
xs = [-1 + (j - 1) / div(M, 2) for j in 1:M]
φb = repeat(Φ; inner=M); xb = repeat(xs; outer=N)
nb = length(φb)
progress("start: base M=$M N=$N (NM=$nb); threads=$(Threads.nthreads()); smoke=$SMOKE; rounds=$ROUNDS")

pb = [sl_projection(φb[r], xb[r]) for r in eachindex(φb)]
scale = p_max / maximum(pb)
function noisy(p_unscaled, seed)
    ns = noisy_sinogram(reshape(p_unscaled, :, 1); I0=I0, σ=σ, p_max=p_max * maximum(p_unscaled) / maximum(pb), rng=MersenneTwister(seed))
    return vec(ns.pseudo), vec(ns.y), ns.scale
end
Nb, yb, sb = noisy(pb, 11)
@assert isapprox(sb, scale; rtol=1e-12)

## ---------------------------------------------------------------- stored fine scan (candidates)
fine = 2 / (M * ratio)
kfine = [k for k in 1:(M*ratio-1) if k % ratio != 0]           # fine detector indices strictly inside (-1, 1), base ones excluded
nk = length(kfine)
φc = repeat(Φ; inner=nk); kc = repeat(kfine; outer=N); xc = -1 .+ kc .* fine
pc = [sl_projection(φc[r], xc[r]) for r in eachindex(φc)]
Nc, yc, _ = noisy(pc, 12)                                      # measured once; every method draws from these same data
nc = length(φc)                                                # candidate t ↔ angle (t-1)÷nk + 1, detector kfine[(t-1)%nk + 1]
progress("stored fine scan: $nc candidate rays (4x detector density, all angles)")

## ---------------------------------------------------------------- CV on the base scan only (reference code, unchanged)
cvs = Dict{Int,Vector{Float64}}()
for g in γs
    cvs[g] = vec(cv_angle_pg(gram_rays(φb, xb, g; gind=KTR.gind_ker, ginn=KTR.ginn_pr), reshape(Nb, M, N), I0, ωs, [σ^2]; K=K))
    progress(@sprintf("CV γ=2^%d: %s", log2(g), string(round.(cvs[g]; digits=4))))
end
const γ = argmin(g -> minimum(cvs[g]), γs); ω = ωs[argmin(cvs[γ])]
progress(@sprintf("chosen γ=2^%d ω=2^%d (kept fixed for every refit)%s", log2(γ), log2(ω), γ == maximum(γs) ? "  [γ at the top of its grid]" : ""))

## ---------------------------------------------------------------- kernel blocks (orientation as gram_rays: rows = earlier rays)
function gblock(φT, xT, φS, xS)
    (φT === φS && xT === xS) && return Matrix(gram_rays(φT, xT, γ; gind=KTR.gind_ker, ginn=KTR.ginn_pr))
    W = Matrix{Float64}(undef, length(φT), length(φS)); g = Int64(γ)
    Threads.@threads for s in eachindex(φS)
        for r in eachindex(φT)
            @inbounds W[r, s] = φT[r] == φS[s] ? KTR.gind_ker(xT[r], xS[s], g) : KTR.ginn_pr(xT[r], xS[s], φT[r] - φS[s], 0.0, g)
        end
    end
    return W
end

## ---------------------------------------------------------------- base fit (incremental state with room for the budget)
g256 = [-1 + (k - 1) / 128 for k in 1:256]
truth256 = [sl_image(zx, zy) for zy in g256, zx in g256]
relerr(A, T) = norm(A .- T) / norm(T)
img256(st) = render_rays(st.α, st.φ, st.x, γ, g256, g256) ./ scale
cap = nb + nc ÷ 3                                              # the budget is only known after the base image; checked below
t_build = @elapsed (st = KRState(gblock, φb, xb, Nb, I0, ω, σ^2; cap=cap))
t_fit = @elapsed ((nf, ncg) = fit!(st))
αb = copy(st.α); base256 = img256(st)
progress(@sprintf("base: Gram + PWLS factor %.1f s, fit %.1f s (%d Fisher steps, %d CG its); full-image rel. error %.4f",
                  t_build, t_fit, nf, ncg, relerr(base256, truth256)))

## ---------------------------------------------------------------- kr_roi.jl's variance patches (selection rule AND evaluation regions)
side = patch_px / M; w = round(Int, side * 128)
cands = []
for i0 in 1:8:(256-w+1), j0 in 1:8:(256-w+1)
    zc = (g256[j0] + side / 2, g256[i0] + side / 2)
    all(hypot(g256[j], g256[i]) < 1 for i in (i0, i0 + w - 1), j in (j0, j0 + w - 1)) || continue
    push!(cands, (var(base256[i0:i0+w-1, j0:j0+w-1]), zc))
end
sort!(cands; by=first, rev=true)
pA = cands[1][2]
pB = first(c for c in cands if hypot(c[2]...) < 0.6 && maximum(abs.(c[2] .- pA)) > side)[2]
patches = [("A_highest_variance", pA), ("B_interior_detail", pB)]
function crosses_patch(φi, x)
    c, s = cos(φi), sin(φi)
    any(patches) do (_, (cx, cy))
        μs = [c * (cx + dx) - s * (cy + dy) for dx in (-side / 2, side / 2), dy in (-side / 2, side / 2)]
        minimum(μs) <= x <= maximum(μs)
    end
end
sel_var = findall(t -> crosses_patch(φc[t], xc[t]), 1:nc)
B = length(sel_var)
nb + B <= cap || error("budget exceeds preallocated capacity")
progress(@sprintf("budget: %d extra rays (the variance-patch rule of kr_roi.jl; %.0f%% of the candidates), %d per round", B, 100B / nc, B ÷ ROUNDS))

## ---------------------------------------------------------------- scores
"Moving average of `s` along the detector at each angle, over the sorted candidate list `U` (window ±SMOOTH base spacings). O(|U|)."
function smooth_detector(U, s)
    out = similar(s); halfw = SMOOTH * ratio
    ang = (U .- 1) .÷ nk
    lo = 1
    while lo <= length(U)                                       # U is sorted, so each angle is a contiguous run
        hi = lo; while hi < length(U) && ang[hi+1] == ang[lo]; hi += 1; end
        ks = kc[U[lo:hi]]; cs = cumsum(vcat(0.0, s[lo:hi])); n = hi - lo + 1
        a = 1; b = 1
        for j in 1:n                                            # two pointers over the sorted detector positions
            while ks[a] < ks[j] - halfw; a += 1; end
            while b < n && ks[b+1] <= ks[j] + halfw; b += 1; end
            out[lo+j-1] = (cs[b+1] - cs[a]) / (b - a + 1)
        end
        lo = hi + 1
    end
    return out
end
"Scores of the unused candidates U for a rule, plus the raw per-ray quantity (r² or posterior variance) for the figure."
function scores(rule, st, U)
    p̃, pv = predict_unmeasured(st, φc[U], xc[U]; postvar=(rule == "postvar"))
    ṽ = exp.(p̃) ./ I0 .+ σ^2
    rule == "residual" || return 0.5 .* log1p.(pv ./ ṽ), pv
    r2 = (yc[U] .- p̃) .^ 2 ./ ṽ
    return smooth_detector(U, r2), r2
end

## ---------------------------------------------------------------- run every rule from the same base factor
fits = Dict{String,Any}("base" => (copy(αb), copy(φb), copy(xb), copy(Nb)))
traj = Dict{String,Vector{Float64}}()                           # full-image error after each round (entry 1 = base)
timing = Dict{String,Vector{Float64}}()                         # seconds: (score, extend!, fit!) per round
maps = Dict{String,Vector{Float64}}()                           # round-1 raw scores over all candidates (for the figure)
chosen = Dict{String,Vector{Int}}()
sel_rand = sort(randperm(MersenneTwister(7), nc)[1:B])
for rule in ("variance", "random", "residual", "postvar")
    truncate!(st, nb, αb)
    sel = Int[]; traj[rule] = [relerr(base256, truth256)]; timing[rule] = Float64[]
    nrounds = rule in ("variance", "random") ? 1 : ROUNDS
    for rd in 1:nrounds
        t_sc = 0.0
        if rule == "variance"
            new = sel_var
        elseif rule == "random"
            new = sel_rand
        else
            U = setdiff(1:nc, sel)
            t_sc = @elapsed ((sc, raw) = scores(rule, st, U))
            rd == 1 && (maps[rule] = raw)
            m = rd == nrounds ? B - length(sel) : B ÷ nrounds
            new = sort(U[partialsortperm(sc, 1:m; rev=true)])
            rule == "residual" && progress(@sprintf("  residual round %d: mean r² of unused rays %.3f (1 = noise level)", rd, mean(raw)))
        end
        append!(sel, new)
        t_ext = @elapsed extend!(st, φc[new], xc[new], Nc[new])
        t_f = @elapsed ((f_it, f_cg) = fit!(st))
        push!(traj[rule], relerr(img256(st), truth256)); append!(timing[rule], [t_sc, t_ext, t_f])
        progress(@sprintf("%-8s round %d: +%4d rays -> NM=%5d | score %5.1f s, extend %5.1f s, fit %5.1f s (%d Fisher, %d CG) | full-image error %.4f",
                          rule, rd, length(new), nrays(st), t_sc, t_ext, t_f, f_it, f_cg, traj[rule][end]))
    end
    chosen[rule] = sel
    fits[rule] = (copy(st.α), copy(st.φ), copy(st.x), copy(st.N))
end
st = nothing; GC.gc()

## ---------------------------------------------------------------- reference check: re-solve the residual set from scratch
let (αr, φr, xr, Nr) = fits["residual"]
    res = @timed poisson_coefs(reshape(Nr, :, 1), I0, gram_rays(φr, xr, γ; gind=KTR.gind_ker, ginn=KTR.ginn_pr), ω; σ2=σ^2)
    progress(@sprintf("reference solver on the final residual set: %.0f s (Gram + direct Fisher scoring) vs incremental %.0f s total; rel. diff of α %.1e",
                      res.time, sum(timing["residual"]), norm(res.value - αr) / norm(res.value)))
end
GC.gc()

## ---------------------------------------------------------------- evaluation
methods = ["base", "variance", "random", "residual", "postvar"]
rows = []; imgs = Dict{String,Matrix{Float64}}()
for m in methods
    a, φs, xs_, _ = fits[m]
    imgs[m] = render_rays(a, φs, xs_, γ, g256, g256) ./ scale
    row = Dict{String,Any}("method" => m, "extra_rays" => length(a) - nb, "full" => relerr(imgs[m], truth256),
                           "seconds" => m == "base" ? 0.0 : sum(timing[m]))
    for (nm, (cx, cy)) in patches
        zxs = range(cx - side / 2, cx + side / 2; length=Mpatch); zys = range(cy - side / 2, cy + side / 2; length=Mpatch)
        T = [sl_image(zx, zy) for zy in zys, zx in zxs]
        row[nm] = relerr(render_rays(a, φs, xs_, γ, zxs, zys) ./ scale, T)
    end
    push!(rows, row)
    progress(@sprintf("%-9s extra=%5d | full %.4f | patch A %.4f | patch B %.4f | refinement time %.0f s", m, row["extra_rays"],
                      row["full"], row["A_highest_variance"], row["B_interior_detail"], row["seconds"]))
end
cols = ["method", "extra_rays", "full", "A_highest_variance", "B_interior_detail", "seconds"]
open(joinpath(OUT, "results.csv"), "w") do io
    println(io, join(cols, ","))
    for r in rows; println(io, join(string.(getindex.(Ref(r), cols)), ",")); end
end
open(joinpath(OUT, "trajectory.csv"), "w") do io                # full-image error after each round (round 0 = base)
    println(io, "rule,round,extra_rays,full")
    for r in ("residual", "postvar"), (k, e) in enumerate(traj[r])
        println(io, "$r,$(k-1),$(k == ROUNDS + 1 ? B : (k-1)*(B÷ROUNDS)),$e")
    end
end

serialize(joinpath(OUT, "results.jls"), (; rows, imgs, traj, timing, maps, chosen, truth256, patches, B, ROUNDS, nk, N, Φ, kfine, fine, g256, side))
emax = quantile(vec(abs.(imgs["base"] .- truth256)), 0.99)            # shared colour range for the error maps

## ---------------------------------------------------------------- figures (redraw from results.jls without rerunning)
"Extra-ray coverage: per pixel, the number of angles at which the fine detector through that pixel was selected. O(N · pixels)."
function coverage(sel)
    on = falses(nk, N); kpos = Dict(k => i for (i, k) in enumerate(kfine))
    for t in sel; on[(t-1)%nk+1, (t-1)÷nk+1] = true; end
    C = zeros(256, 256)
    for i in 1:N
        c, s = cos(Φ[i]), sin(Φ[i])
        for (a, zy) in enumerate(g256), (b, zx) in enumerate(g256)
            hypot(zx, zy) < 1 || continue
            j = get(kpos, round(Int, (c * zx - s * zy + 1) / fine), 0)
            j > 0 && on[j, i] && (C[a, b] += 1)
        end
    end
    return C
end
fig = Figure(size=(2600, 1500), fontsize=20)
let ax = Axis(fig[1, 1], title="truth, with kr_roi patches", aspect=DataAspect(), yreversed=true)
    hidedecorations!(ax); heatmap!(ax, g256, g256, truth256', colormap=:greys)
    for (_, (cx, cy)) in patches
        lines!(ax, [cx - side / 2, cx + side / 2, cx + side / 2, cx - side / 2, cx - side / 2],
               [cy - side / 2, cy - side / 2, cy + side / 2, cy + side / 2, cy - side / 2]; color=:red, linewidth=3)
    end
end
for (r, (rule, ttl)) in enumerate((("residual", "round-1 r² (data-driven)"), ("postvar", "round-1 posterior variance (model-driven)")))
    A = reshape(maps[rule], nk, N)
    let ax = Axis(fig[r+1, 1], title=ttl, xlabel="fine detector", ylabel="angle index")
        heatmap!(ax, A, colormap=:viridis, colorrange=(0, quantile(vec(A), 0.99)))
    end
end
for (c, m) in enumerate(("variance", "random", "residual", "postvar"))
    r = only(filter(x -> x["method"] == m, rows))
    let ax = Axis(fig[1, c+1], title=@sprintf("%s: error %.4f", m, r["full"]), aspect=DataAspect(), yreversed=true)
        hidedecorations!(ax); heatmap!(ax, g256, g256, imgs[m]', colormap=:greys, colorrange=extrema(truth256))
    end
    let ax = Axis(fig[2, c+1], title="$m: |error|", aspect=DataAspect(), yreversed=true)
        hidedecorations!(ax); heatmap!(ax, g256, g256, abs.(imgs[m] .- truth256)', colormap=:inferno, colorrange=(0, emax))
    end
    let ax = Axis(fig[3, c+1], title="$m: extra-ray coverage", aspect=DataAspect(), yreversed=true)
        hidedecorations!(ax); heatmap!(ax, g256, g256, coverage(chosen[m])', colormap=:inferno)
    end
end
let ax = Axis(fig[4, 2:5], xlabel="extra rays", ylabel="full-image rel. error", title="error versus rays added")
    for (rule, col) in (("residual", :royalblue), ("postvar", :darkorange))
        scatterlines!(ax, [k == ROUNDS ? B : k * (B ÷ ROUNDS) for k in 0:ROUNDS], traj[rule]; label=rule, color=col)
    end
    for (rule, mk) in (("variance", :diamond), ("random", :xcross))
        scatter!(ax, [0, B], traj[rule]; label=rule, marker=mk, markersize=18)
    end
    axislegend(ax; position=:lb)
end
save(joinpath(OUT, "overview.png"), fig)
progress("ALL DONE")
