module StagedKR
# Building blocks of the staged KR-PG protocol (bd blkMgc-dc6.6; design: writeup/primers/staged_protocol.tex).
#   estimate_sigma2   σ² from the raw data of one scan (second differences of adjacent detector bins), no reconstruction
#   weight_spread     how unequal the per-ray log-domain variances 1/λ + σ² are (decides whether Yun's KR would do)
#   golden_angles     projection angles in golden-ratio order: every prefix is nearly evenly spread
#   uniform_angles    iid Uniform[0, π) angles as in Yun & Panaretos' main_tomo_recons.jl (every prefix is iid uniform)
#   gamma_cap         largest log2γ whose kernel is no narrower than a sampling spacing Δ (Nyquist-type cap, bd oqy.11)
#   aperture_sinogram detector bins that average over their width (simulation realism, dc6.6.7)
#   cv_pwls, tune_pwls, tune_near_pwls, polish_omega   fast CV for KR-PG: PWLS surrogate score (dc6.6.2)
#   local_scores, batch_test                           Pearson-residual test of rays the fit has not used (dc6.6.3)
# Include IncrementalKR.jl BEFORE this file. IncrementalKR.jl is not modified; this module only adds to it.

using Statistics, LinearAlgebra
using Distributions: Chisq
using Random: MersenneTwister
import ..IncrementalKR
using ..IncrementalKR: search_log2, cv_pg, predict_unmeasured, KRState

export estimate_sigma2, weight_spread, golden_angles, uniform_angles, gamma_cap, aperture_sinogram
export cv_pwls, tune_pwls, tune_near_pwls, polish_omega, local_scores, batch_test

"""
    aperture_sinogram(imgfn, θdeg, P; os=2, radon) -> P × A line integrals (unit-disc units)

Noise-free sinogram whose detector bins AVERAGE over their width, as a real detector does, instead of sampling one line.
`imgfn(M)` returns the phantom as an M × M image; it is projected at os·P sub-bins with `radon` (skimage.transform.radon) and
each fine bin j (centre x_j = -1 + (j-1)/(P/2), as in akr_benchmark) is the centred box average of its os sub-bins (end taps
weight ½). Removes the bin-scale roughness that sampling a pixelated piecewise-constant image leaves (bd dc6.6.7). `os` even.
"""
function aperture_sinogram(imgfn, θdeg, P::Int; os::Int=2, radon)
    iseven(os) || throw(ArgumentError("os must be even"))
    big = Matrix{Float64}(radon(imgfn(os * P), θdeg)) ./ (os * P ÷ 2)
    out = zeros(P, size(big, 2)); h = os ÷ 2
    for j in 1:P, t in -h:h
        k = os * (j - 1) + 1 + t                      # sub-bin centred on fine bin j is os*(j-1)+1 (1-based)
        1 <= k <= size(big, 1) || continue
        out[j, :] .+= (abs(t) == h ? 0.5 : 1.0) / os .* big[k, :]
    end
    return out
end

"""
    golden_angles(n) -> Vector (radians, in acquisition order, NOT sorted)

θ_k = (k φ π) mod π with φ = (√5 - 1)/2, k = 0..n-1. Any prefix leaves at most three gap sizes (three-distance theorem).
"""
golden_angles(n::Integer) = [mod(k * (sqrt(5) - 1) / 2 * pi, pi) for k in 0:n-1]

"""
    uniform_angles(n; seed=123) -> Vector (radians, in acquisition order, NOT sorted)

θ_k iid Uniform[0, π), as in Yun & Panaretos (main_tomo_recons.jl: `seed!(123); sort(rand(N)) .* π`). Kept in draw order so the
first k angles of a scan are themselves k iid uniform angles; sort only for display.
"""
uniform_angles(n::Integer; seed::Integer=123) = rand(MersenneTwister(seed), n) .* pi

"""
    gamma_cap(Δ) -> log2γ cap (multiple of 1/2)

The Gaussian kernel exp(-γ|z|²) has width 1/√(2γ); requiring it to be at least the sampling spacing Δ gives γ ≤ 1/(2Δ²).
Returned as log2, rounded down to the half-octave grid of the searches. Δ = 2/128 (fitted bins on [-1,1]) gives 11.
"""
gamma_cap(Δ::Real) = floor(2 * log2(1 / (2 * Δ^2))) / 2

"""
    estimate_sigma2(Y, Nc; mincount=10, groups=20) -> (; sigma2, slope, intercept, u, V, n)

`Y` and `Nc` are P × A matrices (rows = ADJACENT detector bins, columns = angles) of log data ŷ = -log(Ñ/I0) and measured
(pseudo-)counts Ñ. With d_j = ŷ_{j-1} - 2ŷ_j + ŷ_{j+1} (the smooth sinogram cancels to O(Δ²p'')),
    E[d_j²/6] ≈ u_j + σ²,   u_j = (1/λ_{j-1} + 4/λ_j + 1/λ_{j+1})/6   (independent noise, Var ŷ ≈ 1/λ + σ²),
with 1/Ñ in place of 1/λ. Triples whose smallest count is below `mincount` are dropped (there 1/Ñ and the log are biased).
The triples are sorted by u into `groups` equal groups; per group the variance of d/√6 is median(d²/6)/0.4549 (median of χ²₁,
robust to the few large d at edges). σ² = max(0, median over groups of (V_b - ū_b)). A weighted line fit V_b ≈ a ū_b + c
gives `slope` a (≈ 1 if I0 and the count model are right) and `intercept` c (a second estimate of σ²).
"""
function estimate_sigma2(Y::AbstractMatrix, Nc::AbstractMatrix; mincount::Real=10, groups::Int=20, q::Real=0.5)
    size(Y) == size(Nc) || throw(DimensionMismatch("Y and Nc must have the same size"))
    a, b, c = 1:size(Y, 1)-2, 2:size(Y, 1)-1, 3:size(Y, 1)
    d2 = (Y[a, :] .- 2 .* Y[b, :] .+ Y[c, :]) .^ 2 ./ 6
    u = (1 ./ Nc[a, :] .+ 4 ./ Nc[b, :] .+ 1 ./ Nc[c, :]) ./ 6
    ok = min.(Nc[a, :], Nc[b, :], Nc[c, :]) .>= mincount
    dv, uv = d2[ok], u[ok]; n = length(dv)
    n >= 10groups || error("estimate_sigma2: only $n usable triples (lower mincount or use more angles)")
    o = sortperm(uv); edges = round.(Int, range(0, n; length=groups + 1))
    cq = quantile(Chisq(1), q)
    V = [quantile(dv[o[edges[g]+1:edges[g+1]]], q) / cq for g in 1:groups]
    ū = [mean(uv[o[edges[g]+1:edges[g+1]]]) for g in 1:groups]
    w = 1 ./ V .^ 2                                       # equal relative precision per group
    sw, su, sv = sum(w), sum(w .* ū), sum(w .* V)
    slope = (sum(w .* ū .* V) - su * sv / sw) / (sum(w .* ū .^ 2) - su^2 / sw)
    intercept = (sv - slope * su) / sw
    return (; sigma2=max(0.0, median(V .- ū)), slope, intercept, u=ū, V, n)
end

"""
    weight_spread(Nc, σ2; q=0.05) -> ρ

Ratio of the (1-q) and q quantiles of the log-domain variances v = 1/max(Ñ,1) + σ² over the rays. ρ ≈ 1: all rays equally
noisy, Yun's constant-variance KR is the right model; ρ ≫ 1: the count weights matter.
"""
function weight_spread(Nc::AbstractArray, σ2::Real; q::Real=0.05)
    v = 1 ./ max.(vec(Nc), 1.0) .+ σ2
    return quantile(v, 1 - q) / quantile(v, q)
end

## ------------------------------------------------------------------ fast CV for KR-PG (PWLS surrogate)

"""
    cv_pwls(W, N, I0, ωs, σ2, folds) -> Vector (one score per ω)

Same held-out-projection score as IncrementalKR.cv_pg (mean over held-out rays of (p̂-p̃)²/(2ṽ) + ½log ṽ, ṽ = e^{p̃}/I0 + σ²),
but each fold's fit is the PWLS solution (W_SS + 2ω V₀) α = p̂_S, V₀ = diag(1/max(N,1) + σ²): the first Fisher-scoring step
started at the data. One Cholesky per (fold, ω), no Fisher iterations: the cost of Yun's cv_gauss.
"""
function cv_pwls(W::AbstractMatrix, N::AbstractVector, I0::Real, ωs, σ2::Real, folds::AbstractVector{Int})
    p̂ = -log.(max.(N, 1.0) ./ I0); v0 = 1 ./ max.(N, 1.0) .+ σ2; score = zeros(length(ωs))
    for k in sort(unique(folds))
        T = findall(==(k), folds); S = findall(!=(k), folds)
        WSS = W[S, S]; WTS = W[T, S]; A = similar(WSS)
        for (a, ω) in enumerate(ωs)
            copyto!(A, WSS); A[diagind(A)] .+= 2ω .* v0[S]
            F = cholesky!(Symmetric(A, :U); check=false)
            issuccess(F) || (score[a] = Inf; continue)          # numerically singular: penalty far too small
            pT = WTS * (F \ p̂[S]); ṽ = exp.(pT) ./ I0 .+ σ2
            score[a] += sum((p̂[T] .- pT) .^ 2 ./ (2 .* ṽ) .+ 0.5 .* log.(ṽ))
        end
    end
    return score ./ length(N)
end

"""
    tune_pwls(gramfn, N, I0, σ2, folds; lγ=8:2:14, lω=-6:2:6, γhi=20) -> (γ, ω, info)

Full (γ, ω) search of IncrementalKR.tune_pg (grids extended at edges and refined, ω warm-started across γ), scored by cv_pwls.
info: log2γ, log2ω, γscores, ωscores (Dict log2γ => Dict log2ω => score), seconds.
"""
function tune_pwls(gramfn, N, I0, σ2, folds; lγ=8:2:14, lω=-6:2:6, γhi::Real=20)
    t0 = time(); bestω = Dict{Float64,Float64}(); scores = Dict{Float64,Dict{Float64,Float64}}()
    fγ(ls) = map(ls) do l
        W = gramfn(round(Int, 2.0^l))
        lb, D = search_log2(xs -> cv_pwls(W, N, I0, 2.0 .^ xs, σ2, folds), IncrementalKR._ωstart(bestω, l, lω, true); step=2, lo=-24, hi=24)
        bestω[l] = lb; scores[l] = D
        D[lb]
    end
    ls = filter(<=(γhi), collect(float.(lγ))); isempty(ls) && (ls = [γhi - 2, γhi])      # the cap may lie below the start grid
    lg, Dγ = search_log2(fγ, ls; step=2, lo=2, hi=γhi)
    return round(Int, 2.0^lg), 2.0^bestω[lg], (; log2γ=lg, log2ω=bestω[lg], γscores=Dγ, ωscores=scores, seconds=time() - t0)
end

"""
    tune_near_pwls(gramfn, N, I0, σ2, folds, lg, lw; W0=nothing, γhi=20) -> (γ, ω, info)

Narrow search for a LARGER ray set around the pilot's optimum (lg, lw): log2γ starts at lg-1, lg, lg+1 and steps by 1 while the
best value sits at an edge (search_log2), so it can move in EITHER direction (a small pilot's γ need not carry over: on the
chest slice the pilot chose 2^13 and the base set 2^9). Per γ, a step-1 log2 search for ω started around the best ω of the
nearest γ already searched (lw for the first). `W0`: the Gram matrix at γ = 2^lg if already at hand (the solver's).
"""
function tune_near_pwls(gramfn, N, I0, σ2, folds, lg, lw; W0=nothing, γhi::Real=20)
    t0 = time(); bestω = Dict{Float64,Float64}(); scores = Dict{Float64,Dict{Float64,Float64}}()
    fγ(ls) = map(ls) do l
        W = (l == lg && W0 !== nothing) ? W0 : gramfn(round(Int, 2.0^l))
        c = isempty(bestω) ? lw : bestω[collect(keys(bestω))[argmin(abs.(collect(keys(bestω)) .- l))]]
        b, D = search_log2(xs -> cv_pwls(W, N, I0, 2.0 .^ xs, σ2, folds), [c - 1, c, c + 1]; step=1, lo=-24, hi=24)
        bestω[l] = b; scores[l] = D
        D[b]
    end
    lg = min(lg, γhi)
    l, Dγ = search_log2(fγ, [lg - 1, lg, lg + 1]; step=1, lo=2, hi=γhi)
    return round(Int, 2.0^l), 2.0^bestω[l], (; log2γ=l, log2ω=bestω[l], γscores=Dγ, ωscores=scores, seconds=time() - t0)
end

"""
    polish_omega(W, N, I0, σ2, folds, lw; step=1) -> (log2ω, Dict)

Re-score log2ω around the surrogate's choice lw with the FULL count-likelihood CV (cv_pg): starts at lw-step, lw, lw+step and
keeps stepping while the best value sits at an edge (search_log2), so a systematic offset of the surrogate is corrected.
Typically 3-5 full evaluations instead of a whole search.
"""
function polish_omega(W, N, I0, σ2, folds, lw; step::Real=1.0)
    b, D = search_log2(xs -> cv_pg(W, N, I0, 2.0 .^ xs, σ2, folds), [lw - step, lw, lw + step]; step=step, lo=-24, hi=24)
    return b, D
end

## ------------------------------------------------------------------ residual test of unused rays

"""
    local_scores(ang, det, r2, λ; halfw) -> (score, w, λmean)

Moving average of r2 (and λ) along the detector within ±halfw fine bins, separately per angle. `ang`, `det` are the angle index
and detector index of each ray; rays must be sorted by (ang, det).
"""
function local_scores(ang::AbstractVector{<:Integer}, det::AbstractVector{<:Integer}, r2, λ; halfw::Integer)
    out = similar(r2, Float64); w = similar(out); lm = similar(out); lo = 1
    while lo <= length(ang)
        hi = lo; while hi < length(ang) && ang[hi+1] == ang[lo]; hi += 1; end
        ks = det[lo:hi]; cs = cumsum(vcat(0.0, r2[lo:hi])); cl = cumsum(vcat(0.0, λ[lo:hi])); n = hi - lo + 1; a = 1; b = 1
        for j in 1:n
            while ks[a] < ks[j] - halfw; a += 1; end
            while b < n && ks[b+1] <= ks[j] + halfw; b += 1; end
            w[lo+j-1] = b - a + 1; out[lo+j-1] = (cs[b+1] - cs[a]) / w[lo+j-1]; lm[lo+j-1] = (cl[b+1] - cl[a]) / w[lo+j-1]
        end
        lo = hi + 1
    end
    return out, w, lm
end

"""
    batch_test(st, φ, x, N, ang, det; halfw=8, Z=3) -> (; frac, mean_r2, ratio)

Pearson-residual test of rays the fit has NOT used (e.g. a newly acquired batch of angles), sorted by (ang, det):
r = (N - λ̃)/sqrt(λ̃(1 + σ²λ̃)) with λ̃ = I0 e^{-W_tS α} (no solve), local mean of r² vs its null 1 + Z sqrt((2 + 1/λ̃)/w).
frac = share of significant rays; ratio = score / threshold per ray (> 1: significant).
"""
function batch_test(st::KRState, φ, x, N, ang, det; halfw::Integer=8, Z::Real=3)
    p̃, _ = predict_unmeasured(st, φ, x)
    λ̃ = st.I0 .* exp.(-p̃); r2 = (N .- λ̃) .^ 2 ./ (λ̃ .* (1 .+ st.σ2 .* λ̃))
    sc, w, lm = local_scores(ang, det, r2, λ̃; halfw=halfw)
    ratio = sc ./ (1 .+ Z .* sqrt.((2 .+ 1 ./ lm) ./ w))
    return (; frac=mean(ratio .> 1), mean_r2=mean(r2), ratio)
end

end # module
