module IncrementalKR
# Incremental Poisson-Gaussian kernel reconstruction for a GROWING set of rays (ROI refinement, adaptive scanning).
# Companion to PoissonKR.jl (unchanged): same model, same objective, same Fisher-scoring step; only the linear algebra differs.
#
# Model and objective (see PoissonKR.jl header): J(α) = Σ ℓ(p) + ω αᵀWα, p = Wα, ℓ = negative-binomial NLL.
# Fisher-scoring step k:  (W + 2ω V_k) α⁺ = z,  V_k = diag(1/λ + σ²),  z = p + 1 - N/λ.
#
# Why not just re-factor?  V_k depends on the current λ, so W + 2ωV_k changes every iteration and any stored factor is stale.
# What we keep fixed instead is the PWLS matrix
#     A₀ = W + 2ω V₀,   V₀ = diag(1/max(N,1) + σ²),
# which depends only on the data. Its Cholesky factor L (A₀ = L Lᵀ) is
#   (1) EXTENDED by bordering when rays are added (the old block of L is never touched):
#         [A₀  B ]   [L   0 ] [Lᵀ  C ]
#         [Bᵀ  D ] = [Cᵀ  L₂] [0   L₂ᵀ],   C = L⁻¹B,   L₂ = chol(D - CᵀC),
#       with B = W_{old,new}, D = W_{new,new} + 2ω V₀,new.  Cost O(n²m + nm² + m³) instead of O((n+m)³), and only the
#       new kernel blocks are computed;
#   (2) used as the PRECONDITIONER for conjugate gradients on each Fisher step. Near the solution λ ≈ N, so
#       A₀⁻¹(W + 2ωV_k) = I + A₀⁻¹ 2ω(V_k - V₀) has eigenvalues in [min(V_k/V₀), max(V_k/V₀)] (V₀-weighted, since
#       2ωV₀ ⪯ A₀), i.e. close to 1: a few O(n²) CG iterations replace an O(n³) factorization.
#   (3) a byproduct: the posterior (Laplace / PWLS) variance of the line integral of an UNMEASURED ray t,
#         Var(p_t | data) ≈ (W_tt - ‖L⁻¹ W_{S,t}‖²) / (2ω),
#       under the Gaussian prior p ~ N(0, W/2ω) that the penalty ω‖f‖² encodes (Yun & Panaretos, Remark 3.10).
#
# Storage is preallocated for `cap` rays (W and L: 2·cap² doubles). The leading n×n blocks are the current problem;
# `truncate!(st, n0)` goes back to an earlier ray set at no cost (the leading blocks are never modified by `extend!`).

using LinearAlgebra
using Statistics: mean

export KRState, extend!, truncate!, fit!, predict_unmeasured, nrays, set_omega!
export angle_folds, cv_pg, cv_gauss, search_log2, tune_pg, tune_gauss, gauss_coefs

_loss(p, N, I0, σ2) = σ2 > 0 ? sum(N .* p .+ (N .+ 1 / σ2) .* log1p.(σ2 .* I0 .* exp.(-p))) : sum(I0 .* exp.(-p) .+ N .* p)
_dloss(λ, N, σ2) = (N .- λ) ./ (1 .+ σ2 .* λ)

mutable struct KRState
    gram_block::Any            # (φT, xT, φS, xS) -> Matrix W[T, S]; `nothing` for a fixed matrix (no extend!)
    I0::Float64
    ω::Float64
    σ2::Float64
    n::Int
    φ::Vector{Float64}
    x::Vector{Float64}
    N::Vector{Float64}
    W::Matrix{Float64}         # cap × cap; leading n×n block = Gram matrix (full, symmetric)
    L::Matrix{Float64}         # cap × cap; leading n×n lower triangle = chol(W + 2ω V₀)
    α::Vector{Float64}
    jitter::Float64            # diagonal jitter that was needed (0 if none)
end

nrays(st::KRState) = st.n
_Wv(st) = view(st.W, 1:st.n, 1:st.n)
_Lv(st) = LowerTriangular(view(st.L, 1:st.n, 1:st.n))
_v0(N, σ2) = 1 ./ max.(N, 1.0) .+ σ2

# in-place Cholesky of a (possibly strided) block, lower triangle; adds jitter if W is only numerically PSD
function _chol!(Ablk::AbstractMatrix{Float64}, jit0::Float64)
    d0 = diag(Ablk); B = copy(Ablk)
    jit = jit0
    for _ in 1:8
        copyto!(Ablk, B); jit > 0 && (Ablk[diagind(Ablk)] .= d0 .+ jit)
        _, info = LAPACK.potrf!('L', Ablk)
        info == 0 && return jit
        jit = jit == 0 ? 1e-10 * max(maximum(abs, d0), 1.0) : 100jit
    end
    error("Cholesky failed even with jitter $jit; increase ω.")
end

"""
    KRState(gram_block, φ, x, N, I0, ω, σ2; cap) -> KRState

Initial state for rays (φ, x) with counts N; `gram_block(φT, xT, φS, xS)` returns the kernel block W[T,S].
Builds W and the PWLS factor L; α starts at the PWLS solution A₀ α = p̂ (call `fit!` to get the penalized-likelihood fit).
"""
function KRState(gram_block, φ, x, N, I0, ω, σ2; cap::Int=length(φ))
    n = length(φ); cap >= n || error("cap < number of rays")
    W = Matrix{Float64}(undef, cap, cap); L = Matrix{Float64}(undef, cap, cap)
    W[1:n, 1:n] = gram_block(φ, x, φ, x)
    Lv = view(L, 1:n, 1:n); copyto!(Lv, view(W, 1:n, 1:n))
    Lv[diagind(Lv)] .+= 2ω .* _v0(N, σ2)
    jit = _chol!(Lv, 0.0)
    st = KRState(gram_block, float(I0), float(ω), float(σ2), n, collect(φ), collect(x), collect(float.(N)), W, L, zeros(n), jit)
    st.α = _Lv(st)' \ (_Lv(st) \ (-log.(max.(st.N, 1.0) ./ I0)))
    return st
end

"""
    extend!(st, φnew, xnew, Nnew; warm=true) -> st

Add rays: computes only the new kernel blocks, borders the Cholesky factor, and extends α by zeros
(which leaves the fitted line integrals of the old rays unchanged and predicts the new ones). Call `fit!` afterwards.
"""
function extend!(st::KRState, φn, xn, Nn)
    n, m = st.n, length(φn)
    n + m <= size(st.W, 1) || error("capacity exceeded: increase cap")
    old, new = 1:n, n+1:n+m
    B = st.gram_block(st.φ, st.x, φn, xn)                       # W[old, new]   (n × m)
    D = st.gram_block(φn, xn, φn, xn)                           # W[new, new]
    st.W[old, new] = B; st.W[new, old] = B'; st.W[new, new] = D
    C = _Lv(st) \ B                                             # L⁻¹B, one triangular solve with m right-hand sides
    S = view(st.L, new, new)
    copyto!(S, D); S[diagind(S)] .+= 2st.ω .* _v0(Nn, st.σ2) .+ st.jitter
    BLAS.syrk!('L', 'T', -1.0, C, 1.0, S)                       # S = D + 2ωV₀ - CᵀC (lower triangle)
    for j in 1:m, i in 1:j-1; S[i, j] = S[j, i]; end            # symmetrize before the jitter-safe Cholesky
    st.jitter = max(st.jitter, _chol!(S, 0.0))
    st.L[new, old] = C'
    append!(st.φ, φn); append!(st.x, xn); append!(st.N, float.(Nn)); append!(st.α, zeros(m))
    st.n = n + m
    return st
end

"Go back to the first n0 rays (the leading blocks of W and L are exactly the factor of that problem)."
function truncate!(st::KRState, n0::Int, α0::AbstractVector)
    n0 <= st.n || error("can only truncate")
    resize!(st.φ, n0); resize!(st.x, n0); resize!(st.N, n0)
    st.n = n0; st.α = collect(α0)
    return st
end

# preconditioned CG for (W + 2ω diag(v)) a = z, preconditioner A₀ = L Lᵀ; returns (a, iterations)
function _pcg(st, v, z, a0; rtol=1e-10, maxit=200)
    Wv, L = Symmetric(_Wv(st)), _Lv(st)
    Aop(u) = Wv * u .+ 2st.ω .* v .* u
    a = copy(a0); r = z .- Aop(a)
    zr = L' \ (L \ r); d = copy(zr); rz = dot(r, zr); nz = norm(z)
    for it in 1:maxit
        norm(r) <= rtol * nz && return a, it - 1
        Ad = Aop(d); s = rz / dot(d, Ad)
        a .+= s .* d; r .-= s .* Ad
        zr = L' \ (L \ r); rz_new = dot(r, zr)
        d .= zr .+ (rz_new / rz) .* d; rz = rz_new
    end
    return a, maxit
end

"""
    fit!(st; maxit=30, tol=1e-9, verbose=false) -> (iters, cg_iters)

Damped Fisher scoring for J(α), each step solved by PCG with the fixed PWLS preconditioner. Same objective, step and
stopping rule as PoissonKR.poisson_coefs, so the results agree to solver tolerance. Starts from the current st.α.
"""
function fit!(st::KRState; maxit::Int=30, tol::Float64=1e-9, verbose::Bool=false)
    Wv = Symmetric(_Wv(st)); N, I0, ω, σ2 = st.N, st.I0, st.ω, st.σ2
    α = st.α; p = Wv * α
    obj(p, α) = _loss(p, N, I0, σ2) + ω * dot(α, p)
    Jcur = obj(p, α); cgtot = 0
    for it in 1:maxit
        λ = I0 .* exp.(-p)
        r = _dloss(λ, N, σ2) .+ 2ω .* α
        rel = norm(r) / (norm(N) + 1)
        verbose && @info "IncrementalKR.fit!" it Jcur rel
        rel < tol && (st.α = α; return it - 1, cgtot)
        v = 1 ./ λ .+ σ2; z = p .+ 1 .- N ./ λ
        # inexact Newton: solve each step only as accurately as the current outer residual warrants
        αn, k = _pcg(st, v, z, α; rtol=clamp(0.1 * rel, 1e-11, 1e-3)); cgtot += k
        d = αn .- α; Wd = Wv * d
        slope = dot(r, Wd)
        slope < 0 || (st.α = α; return it, cgtot)
        t = 1.0; Jnew = Jcur
        while true
            αt = α .+ t .* d; pt = p .+ t .* Wd; Jt = obj(pt, αt)
            if Jt <= Jcur + 1e-4 * t * slope || t < 1e-6
                α, p, Jnew = αt, pt, Jt; break
            end
            t /= 2
        end
        abs(Jcur - Jnew) <= 1e-14 * (abs(Jcur) + 1) && (st.α = α; return it, cgtot)
        Jcur = Jnew
    end
    st.α = α
    return maxit, cgtot
end

"""
    predict_unmeasured(st, φT, xT; postvar=false, chunk=2048) -> (p̃, var)

Predicted line integrals p̃ = W[T,S] α of unmeasured rays (no solve), and optionally their posterior variance
(W_tt - ‖L⁻¹W[S,t]‖²)/(2ω) (one triangular solve per chunk). Kernel blocks are computed in chunks and discarded.
"""
function predict_unmeasured(st::KRState, φT, xT; postvar::Bool=false, chunk::Int=2048)
    nT = length(φT); p = zeros(nT); pv = postvar ? zeros(nT) : Float64[]
    for lo in 1:chunk:nT
        r = lo:min(lo + chunk - 1, nT)
        B = st.gram_block(st.φ, st.x, φT[r], xT[r])                # W[S, T]  (n × chunk)
        p[r] = B' * st.α
        if postvar
            C = _Lv(st) \ B
            dTT = [st.gram_block([φT[t]], [xT[t]], [φT[t]], [xT[t]])[1] for t in r]
            pv[r] = max.(dTT .- vec(sum(abs2, C; dims=1)), 0.0) ./ (2st.ω)
        end
    end
    return p, pv
end

## ------------------------------------------------------------------ fixed-matrix states (used by cross-validation)

"""
    KRState(W::AbstractMatrix, N, I0, ω, σ2) -> KRState

State for a precomputed Gram matrix (copied); `extend!` is not available. Used for the CV folds.
"""
function KRState(W::AbstractMatrix, N, I0, ω, σ2)
    n = size(W, 1)
    st = KRState(nothing, float(I0), float(ω), float(σ2), n, collect(1.0:n), zeros(n), collect(float.(N)),
                 Matrix{Float64}(W), Matrix{Float64}(undef, n, n), zeros(n), 0.0)
    _refactor!(st)
    st.α = _Lv(st)' \ (_Lv(st) \ (-log.(max.(st.N, 1.0) ./ st.I0)))
    return st
end

function _refactor!(st::KRState)
    Lv = view(st.L, 1:st.n, 1:st.n); copyto!(Lv, view(st.W, 1:st.n, 1:st.n))
    Lv[diagind(Lv)] .+= 2st.ω .* _v0(st.N, st.σ2)
    st.jitter = _chol!(Lv, 0.0)
    return st
end

"Change ω: re-factor the PWLS preconditioner (one Cholesky). α is kept as a warm start."
set_omega!(st::KRState, ω) = (st.ω = float(ω); _refactor!(st))

## ------------------------------------------------------------------ cross-validation over held-out projections

"Interleaved K-fold assignment by projection angle (all rays of one angle share a fold), for any ray set."
function angle_folds(φ::AbstractVector, K::Int)
    u = sort(unique(φ))
    return [mod(searchsortedfirst(u, a) - 1, K) + 1 for a in φ]
end

"""
    cv_pg(W, N, I0, ωs, σ2, folds) -> Vector (one score per ω)

Hold-out-projection CV score of the Poisson-Gaussian KR, the same score as PoissonKR.cv_angle_pg:
mean over held-out rays of (p̂ - p̃)²/(2ṽ) + ½ log ṽ, p̃ = W_TS α_S, ṽ = e^{p̃}/I0 + σ². Per fold: one PWLS Cholesky per ω
(instead of one per Newton step) and Fisher scoring by PCG, warm-started along the ω path.
"""
function cv_pg(W::AbstractMatrix, N::AbstractVector, I0::Real, ωs, σ2::Real, folds::AbstractVector{Int}; tol::Real=1e-7)
    p̂ = -log.(max.(N, 1.0) ./ I0); score = zeros(length(ωs))
    for k in sort(unique(folds))
        T = findall(==(k), folds); S = findall(!=(k), folds)
        WTS = W[T, S]
        st = KRState(view(W, S, S), N[S], I0, ωs[1], σ2)
        for (a, ω) in enumerate(ωs)
            a > 1 && set_omega!(st, ω)
            fit!(st; tol=tol)                                       # CV scores need far less than 1e-9
            pT = WTS * st.α; ṽ = exp.(pT) ./ I0 .+ σ2
            score[a] += sum((p̂[T] .- pT) .^ 2 ./ (2 .* ṽ) .+ 0.5 .* log.(ṽ))
        end
    end
    return score ./ length(N)
end

"Gaussian-loss KR (Yun & Panaretos): α = (W + νI)⁻¹ Y."
function gauss_coefs(W::AbstractMatrix, Y::AbstractVector, ν::Real)
    A = Matrix{Float64}(W); A[diagind(A)] .+= ν
    return cholesky!(Symmetric(A, :U)) \ Y
end

"""
    cv_gauss(W, Y, νs, folds) -> Vector   (mean held-out squared error per ν)

Hold-out-projection CV for the Gaussian-loss KR (the score of PoissonKR.cv_angle_gaussian), one Cholesky per (fold, ν).
(An eigendecomposition per fold would make each ν O(n²), but at n ≈ 5000 it costs as much as ~40 Cholesky factorizations,
far more than the 5-10 ν values a search needs.)
"""
function cv_gauss(W::AbstractMatrix, Y::AbstractVector, νs, folds::AbstractVector{Int})
    score = zeros(length(νs))
    for k in sort(unique(folds))
        T = findall(==(k), folds); S = findall(!=(k), folds)
        WSS = Matrix{Float64}(view(W, S, S)); WTS = W[T, S]; A = similar(WSS)
        for (a, ν) in enumerate(νs)
            copyto!(A, WSS); A[diagind(A)] .+= ν
            F = cholesky!(Symmetric(A, :U); check=false)
            issuccess(F) || (score[a] = Inf; continue)
            score[a] += sum(abs2, Y[T] .- WTS * (F \ Y[S]))
        end
    end
    return score ./ length(Y)
end

## ------------------------------------------------------------------ parameter search on a log2 scale

"""
    search_log2(f, ls; step=2, lo=-Inf, hi=Inf) -> (best, D)

Minimize a CV score over log2-parameters. `f(xs)` returns the scores of a vector of log2 values. Evaluates the grid `ls`,
EXTENDS it by `step` while the minimum sits at an edge (up to [lo, hi]), then refines by ±step/2 around the minimum.
D maps every evaluated log2 value to its score.
"""
function search_log2(f, ls; step::Real=2.0, lo::Real=-Inf, hi::Real=Inf)
    D = Dict{Float64,Float64}()
    function ev(xs)
        new = [float(x) for x in xs if !haskey(D, float(x)) && lo <= x <= hi]
        isempty(new) && return
        for (x, v) in zip(new, f(new)); D[x] = v; end
    end
    best() = (ks = sort(collect(keys(D))); ks[argmin([D[k] for k in ks])])
    ev(ls)
    while true
        ks = sort(collect(keys(D))); b = best()
        if b == ks[end] && b + step <= hi
            ev([b + step])
        elseif b == ks[1] && b - step >= lo
            ev([b - step])
        else
            break
        end
    end
    b = best(); ev([b - step / 2, b + step / 2])
    return best(), D
end

# Starting ω (or ν) grid for kernel width log2γ = l: with `warm`, three points (step 2) around the optimum of the NEAREST
# kernel width already searched (the optimal penalty moves smoothly with γ); otherwise, or for the first γ, the full grid.
# search_log2 still extends this grid while the optimum sits at an edge and then refines it, so warm starting only saves
# evaluations (~5 instead of ~9 per γ), it does not restrict the search.
function _ωstart(best::Dict{Float64,Float64}, l, lfull, warm::Bool)
    (warm && !isempty(best)) || return collect(lfull)
    ks = collect(keys(best)); b = best[ks[argmin(abs.(ks .- l))]]
    return [b - 2, b, b + 2]
end

"""
    tune_pg(gramfn, N, I0, σ2, folds; lγ=8:2:14, lω=-6:2:6, verbose=nothing) -> (γ, ω, info)

Choose the kernel width γ and penalty ω of the Poisson-Gaussian KR by hold-out-projection CV, with both grids extended
at their edges and refined (search_log2). `gramfn(γ)` returns the Gram matrix of the rays for kernel width γ.
`warm` (default true): start each γ's ω search around the nearest searched γ's optimum (see _ωstart). `tol`: Fisher
scoring tolerance of the CV fits.
"""
function tune_pg(gramfn, N, I0, σ2, folds; lγ=8:2:14, lω=-6:2:6, verbose=nothing, warm::Bool=true, tol::Real=1e-7)
    bestω = Dict{Float64,Float64}(); scores = Dict{Float64,Dict{Float64,Float64}}()
    fγ(ls) = map(ls) do l
        W = gramfn(round(Int, 2.0^l))
        lb, D = search_log2(xs -> cv_pg(W, N, I0, 2.0 .^ xs, σ2, folds; tol=tol), _ωstart(bestω, l, lω, warm); step=2, lo=-24, hi=24)
        bestω[l] = lb; scores[l] = D
        verbose === nothing || verbose(l, lb, D[lb])
        D[lb]
    end
    lg, Dγ = search_log2(fγ, collect(lγ); step=2, lo=2, hi=20)
    return round(Int, 2.0^lg), 2.0^bestω[lg], (; log2γ=lg, log2ω=bestω[lg], γscores=Dγ, ωscores=scores)
end

"Same search for the Gaussian-loss KR (ν instead of ω), on Y = p̂."
function tune_gauss(gramfn, Y, folds; lγ=8:2:14, lν=-12:2:0, verbose=nothing, warm::Bool=true)
    bestν = Dict{Float64,Float64}()
    fγ(ls) = map(ls) do l
        W = gramfn(round(Int, 2.0^l))
        lb, D = search_log2(xs -> cv_gauss(W, Y, 2.0 .^ xs, folds), _ωstart(bestν, l, lν, warm); step=2, lo=-30, hi=10)
        bestν[l] = lb
        verbose === nothing || verbose(l, lb, D[lb])
        D[lb]
    end
    lg, Dγ = search_log2(fγ, collect(lγ); step=2, lo=2, hi=20)
    return round(Int, 2.0^lg), 2.0^bestν[lg], (; log2γ=lg, log2ν=bestν[lg], γscores=Dγ)
end

end # module
