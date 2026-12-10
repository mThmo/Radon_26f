module KRPG
# Clean implementation of Yun & Panaretos' kernel reconstruction (KR) and our KR-PG, written to follow
# writeup/guide/kr_pg_walkthrough.tex line by line (bd blkMgc-e4w). Nothing else: no adaptive rays, no surrogate tuning.
#
#   rays          a ray (φ, x) is the line {z : cos φ z_x - sin φ z_y = x} in the unit disc (Yun's convention, as KRRays.jl)
#   Gram matrix   W[r,s] = ∫∫ K(z_r(t), z_s(t')) dt dt', K(z1,z2) = exp(-γ|z1-z2|²): exact closed form (erf and the bivariate
#                 normal CDF, Genz's algorithm) from KR3D.jl, used with in-plane rays (tested in test/test_kr3d.jl)
#   f̂            f̂(z) = Σ_r α_r g_r(z), g_r(z) = ∫ K(z, z_r(t)) dt                        (representer theorem)
#   KR            (W + νI) α = ŷ                                                         (squared-error loss)
#   KR-PG         minimize J(α) = Σ ℓ(p_k) + ω αᵀWα, p = Wα, λ = I0 e^{-p},
#                 ℓ(p) = N p + (N + 1/σ²) log(1 + σ²λ)    (negative binomial; σ² = 0: Poisson, ℓ = λ + N p)
#                 Fisher scoring: (W + 2ωV) α⁺ = z,  V = diag(1/λ + σ²),  z = p + 1 - N/λ,  Armijo backtracking on J,
#                 started from the weighted solve (W + 2ω diag(1/max(N,1) + σ²)) α⁰ = ŷ
#   CV            hold out whole projections (K interleaved angle groups); score KR by squared error, KR-PG by the Gaussian
#                 approximation (ŷ - p̃)²/(2τ̃²) + ½ log τ̃², τ̃² = e^{p̃}/I0 + σ²
#   parameters    γ ≤ γmax = 1/(2Δ²) (kernel no narrower than the detector spacing Δ); see `tune`.
#
# The ONE speed-up (`solver=:pcg`, the default for long runs) changes only how each Fisher step's linear system is solved:
# conjugate gradients preconditioned with the Cholesky factor of the fixed matrix W + 2ω V₀ (V₀ from the data), solved to a
# relative residual of 1e-12. It returns the same α as `solver=:chol` (one Cholesky per step) to ~1e-9 (test/test_krpg.jl).

using LinearAlgebra
using ..KR3D: gram_entry, gen

export gram, cross_gram, render, kr_fit, pg_fit, nb_loss, angle_folds, cv_kr, cv_pg, search_log2, tune, gamma_max

## ------------------------------------------------------------------ geometry, Gram matrix, rendering
_ray(φ, x) = ((x * cos(φ), -x * sin(φ), 0.0), (sin(φ), cos(φ), 0.0), sqrt(max(1 - x^2, 0.0)))   # (a, u, h): z(t) = a + t u, |t| ≤ h

"Gram matrix W[r,s] of the rays (φ, x) for kernel width γ (exact, symmetric)."
function gram(φ::AbstractVector, x::AbstractVector, γ::Real)
    n = length(φ); W = Matrix{Float64}(undef, n, n); R = [_ray(φ[r], x[r]) for r in 1:n]; γ = Float64(γ)
    Threads.@threads for s in 1:n
        a2, u2, h2 = R[s]
        for r in 1:s
            a1, u1, h1 = R[r]
            W[r, s] = gram_entry(a1, u1, h1, a2, u2, h2, γ)
        end
    end
    for s in 1:n, r in s+1:n; W[r, s] = W[s, r]; end
    return W
end

"Cross block W[T,S] between two ray sets."
function cross_gram(φT, xT, φS, xS, γ::Real)
    RT = [_ray(φT[r], xT[r]) for r in eachindex(φT)]; RS = [_ray(φS[s], xS[s]) for s in eachindex(φS)]
    W = Matrix{Float64}(undef, length(RT), length(RS)); γ = Float64(γ)
    Threads.@threads for s in eachindex(RS)
        a2, u2, h2 = RS[s]
        for r in eachindex(RT); W[r, s] = gram_entry(RT[r]..., a2, u2, h2, γ); end
    end
    return W
end

"f̂ on the pixel grid: A[i, j] = f̂(z_x = g[j], z_y = g[i]) inside the unit disc, 0 outside (orientation of KRRays.render_rays)."
function render(α::AbstractVector, φ::AbstractVector, x::AbstractVector, γ::Real, g::AbstractVector)
    R = [_ray(φ[r], x[r]) for r in eachindex(φ)]; γ = Float64(γ); sγ = sqrt(γ); A = zeros(length(g), length(g))
    Threads.@threads for j in eachindex(g)
        for i in eachindex(g)
            g[j]^2 + g[i]^2 < 1 || continue
            s = 0.0
            @inbounds for r in eachindex(α)
                s += α[r] * gen(g[j], g[i], 0.0, R[r][1], R[r][2], R[r][3], γ, sγ)
            end
            A[i, j] = s
        end
    end
    return A
end

"Largest kernel width parameter allowed for detector spacing Δ: kernel s.d. 1/√(2γ) ≥ Δ."
gamma_max(Δ::Real) = 1 / (2Δ^2)

## ------------------------------------------------------------------ KR (Yun & Panaretos)
"KR coefficients: (W + νI) α = ŷ."
kr_fit(W::AbstractMatrix, y::AbstractVector, ν::Real) = cholesky(Symmetric(W + ν * I)) \ y

## ------------------------------------------------------------------ KR-PG
"Negative binomial loss Σ ℓ(p) (σ2 = 0: Poisson)."
nb_loss(p, N, I0, σ2) = σ2 > 0 ? sum(N .* p .+ (N .+ 1 / σ2) .* log1p.(σ2 .* I0 .* exp.(-p))) : sum(I0 .* exp.(-p) .+ N .* p)
_dloss(λ, N, σ2) = (N .- λ) ./ (1 .+ σ2 .* λ)          # ℓ'(p) = dℓ/dp  (the score in p is -ℓ')

# solve (W + 2ω diag(v)) a = z: exactly (Cholesky), or by CG preconditioned with the fixed factor F of W + 2ω diag(v₀)
function _solve(W, ω, v, z, F, a0)
    F === nothing && return cholesky(Symmetric(W + Diagonal(2ω .* v))) \ z
    A(u) = W * u .+ 2ω .* v .* u
    a = copy(a0); r = z .- A(a); y = F \ r; d = copy(y); ry = dot(r, y); nz = norm(z)
    for _ in 1:500
        norm(r) <= 1e-12 * nz && break
        Ad = A(d); t = ry / dot(d, Ad)
        a .+= t .* d; r .-= t .* Ad; y = F \ r; ry2 = dot(r, y)
        d .= y .+ (ry2 / ry) .* d; ry = ry2
    end
    return a
end

"""
    pg_fit(W, N, I0, ω, σ2; y=nothing, solver=:chol, α0=nothing, tol=1e-9, maxit=50) -> α

KR-PG coefficients by Fisher scoring with Armijo backtracking (walkthrough Sec. 8). N: (pseudo-)counts. Start: α0 if given,
else the weighted solve with data weights 1/max(N,1) + σ² and right-hand side ŷ = -log(max(N,1)/I0) (or `y`).
Stops when the gradient residual ‖ℓ'(p) + 2ωα‖/(‖N‖+1) < tol.
"""
function pg_fit(W::AbstractMatrix, N::AbstractVector, I0::Real, ω::Real, σ2::Real; y=nothing, solver::Symbol=:chol,
                α0=nothing, tol::Real=1e-9, maxit::Int=50)
    v0 = 1 ./ max.(N, 1.0) .+ σ2
    F = solver === :pcg ? cholesky(Symmetric(W + Diagonal(2ω .* v0))) : nothing
    if α0 === nothing
        ŷ = y === nothing ? -log.(max.(N, 1.0) ./ I0) : y
        α = F === nothing ? cholesky(Symmetric(W + Diagonal(2ω .* v0))) \ ŷ : F \ ŷ
    else
        α = copy(α0)
    end
    p = W * α; J(p, α) = nb_loss(p, N, I0, σ2) + ω * dot(α, p); Jc = J(p, α)
    for _ in 1:maxit
        λ = I0 .* exp.(-p)
        r = _dloss(λ, N, σ2) .+ 2ω .* α                      # ∇J = W r
        norm(r) / (norm(N) + 1) < tol && break
        v = 1 ./ λ .+ σ2; z = p .+ 1 .- N ./ λ
        d = _solve(W, ω, v, z, F, α) .- α; Wd = W * d
        slope = dot(r, Wd); slope < 0 || break               # no descent left: at rounding level
        t = 1.0
        while true
            Jt = J(p .+ t .* Wd, α .+ t .* d)
            if Jt <= Jc + 1e-4 * t * slope || t < 1e-8
                α = α .+ t .* d; p = p .+ t .* Wd; Jc = Jt; break
            end
            t /= 2
        end
    end
    return α
end

## ------------------------------------------------------------------ cross-validation over held-out projections
"Interleaved assignment of angles to K folds (all rays of one angle share a fold)."
angle_folds(φ::AbstractVector, K::Int) = (u = sort(unique(φ)); [mod(searchsortedfirst(u, a) - 1, K) + 1 for a in φ])

"KR CV: mean held-out squared error, one value per ν."
function cv_kr(W, y, νs, folds)
    sc = zeros(length(νs))
    for k in unique(folds)
        T = findall(==(k), folds); S = findall(!=(k), folds); WSS = W[S, S]; WTS = W[T, S]
        for (a, ν) in enumerate(νs)
            F = cholesky(Symmetric(WSS + ν * I); check=false)
            sc[a] += issuccess(F) ? sum(abs2, y[T] .- WTS * (F \ y[S])) : Inf
        end
    end
    return sc ./ length(y)
end

"KR-PG CV: mean held-out Gaussian-approximation score, one value per ω. Fits along the ω list start from the previous fit."
function cv_pg(W, N, y, I0, ωs, σ2, folds; solver::Symbol=:pcg, tol::Real=1e-7)
    sc = zeros(length(ωs))
    for k in unique(folds)
        T = findall(==(k), folds); S = findall(!=(k), folds); WSS = W[S, S]; WTS = W[T, S]; α = nothing
        for (a, ω) in enumerate(ωs)
            try
                α = pg_fit(WSS, N[S], I0, ω, σ2; y=y[S], solver=solver, α0=α, tol=tol)
            catch e                                          # a penalty so small that W + 2ωV is numerically singular:
                e isa PosDefException || rethrow()           # scored Inf, as in cv_kr
                sc[a] = Inf; α = nothing; continue
            end
            p̃ = WTS * α; τ2 = exp.(p̃) ./ I0 .+ σ2
            sc[a] += sum((y[T] .- p̃) .^ 2 ./ (2 .* τ2) .+ 0.5 .* log.(τ2))
        end
    end
    return sc ./ length(y)
end

## ------------------------------------------------------------------ parameter search
"""
    search_log2(f, start; step=2, lo, hi) -> (best, scores)

Minimize f over log2-values: evaluate `start`, add points `step` beyond the current best while it lies on the edge of the
evaluated set (within [lo, hi]), then refine with the two points step/2 either side of the best. f(xs) returns scores.
"""
function search_log2(f, start; step::Real=2.0, lo::Real=-Inf, hi::Real=Inf)
    D = Dict{Float64,Float64}()
    ev(xs) = (new = [float(x) for x in xs if !haskey(D, float(x)) && lo <= x <= hi];
              isempty(new) || for (x, s) in zip(new, f(new)); D[x] = s; end)
    best() = argmin(k -> D[k], collect(keys(D)))
    ev(start)
    while true
        ks = sort(collect(keys(D))); b = best()
        b == ks[end] && b + step <= hi ? ev([b + step]) : b == ks[1] && b - step >= lo ? ev([b - step]) : break
    end
    b = best(); ev([b - step / 2, b + step / 2])
    return best(), D
end

"""
    tune(method, gramfn, data, folds, γmax; nγ=5) -> (log2γ, log2par, info)

Kernel width: log2γ = log2γmax, log2γmax - 1, … (from the cap downwards, nγ values; continued one octave at a time while the
widest one evaluated is the best, at most 12 octaves below the cap). Penalty (ν for KR, ω for KR-PG): `search_log2` with step 2
(factor 4) and refinement to step 1 (factor 2), started for each γ at the previous γ's optimum. method = :kr (data = y) or
:pg (data = (N, y, I0, σ2)). gramfn(γ) returns the Gram matrix. info[log2γ] = (best log2par, its score, all scores).
"""
function tune(method::Symbol, gramfn, data, folds, γmax::Real; nγ::Int=5, solver::Symbol=:pcg)
    top = floor(log2(γmax))
    start = method === :kr ? [-8.0, -6.0, -4.0] : [-2.0, 0.0, 2.0]
    lo, hi = method === :kr ? (-30.0, 10.0) : (-20.0, 20.0)
    res = Dict{Float64,Tuple{Float64,Float64,Dict{Float64,Float64}}}(); prev = nothing; lg = top
    best() = argmin(k -> res[k][2], collect(keys(res)))
    while true
        W = gramfn(2.0^lg)
        f = method === :kr ? (xs -> cv_kr(W, data, 2.0 .^ xs, folds)) :
                             (xs -> cv_pg(W, data.N, data.y, data.I0, 2.0 .^ xs, data.σ2, folds; solver=solver))
        b, D = search_log2(f, prev === nothing ? start : [prev - 2, prev, prev + 2]; step=2.0, lo=lo, hi=hi)
        res[lg] = (b, D[b], D); prev = b; W = nothing; GC.gc()
        lg -= 1
        (length(res) < nγ || (best() == lg + 1 && lg >= top - 12)) || break
    end
    lgb = best()
    return lgb, res[lgb][1], res
end

end # module
