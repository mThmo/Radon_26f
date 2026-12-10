module PoissonKR
# Poisson-Gaussian extension of Yun & Panaretos' kernel reconstruction (KR).
# Companion to src/KernelTomoRecons.jl: takes the same W = thrd_gweight(...) and
# back = thrd_gbckproj(...) objects, and uses the same unit-ball sinogram scaling.
# Theory: writeups/derivation/poisson_normal_equations.tex and RKHS_theory.ipynb.
#
# Model: counts N with mean λ = I0 e^{-p}, p = W α, and variance λ + σ²λ² (Poisson with a random
# multiplicative gain; σ² = extra variance of the line integral -log(N/I0), so Var(p̂) ≈ 1/λ + σ²).
# Data may be non-integer "pseudo-counts" (see NoiseGen.jl); zero counts are allowed.
# Penalized loss (penalty is ω‖f‖², NOT τ/2):
#     J(α) = Σ ℓ(p; N) + ω αᵀWα,   ℓ(p) = N p + (N + 1/σ²) log(1 + σ² I0 e^{-p})   (σ→0: I0 e^{-p} + N p)
#     ℓ is the negative-binomial NLL with mean λ and dispersion σ² (size 1/σ²), up to a constant.
#     ℓ'(p) = (N-λ)/(1+σ²λ)
# Fisher-scoring / IRLS step:  (W + 2ω diag(v)) α_new = z,  z = p + 1 - N/λ   (σ=0: exact Newton)
# Fixed point:                 2ω α = (λ - N)/(1 + σ²λ)
#
# NOTE: thrd_gweight returns Symmetric(W) whose parent array only holds the UPPER triangle
# (lower blocks are zero). Never use parent(W); always use Matrix(W) or W * v.

using LinearAlgebra
using Statistics: mean

export line_integrals
export pwls_coefs, pwls_recons
export poisson_coefs, poisson_recons
export ridge_eigen, ridge_path_scores
export cv_angle_gaussian, cv_angle_pg

"""
    line_integrals(counts, I0) -> Matrix{Float64}

Line-integral estimates p̂ = -log(max(N,1)/I0) (counts below 1 photon clamped to 1).
"""
line_integrals(counts::Matrix{Float64}, I0::Real) = -log.(max.(counts, 1.0) ./ I0)

## ------------------------------------------------------------------ linear algebra helper

# W is only numerically PSD (bvncdf is an approximation; tiny negative eigenvalues ~1e-6 occur at M ≥ 80),
# so for very small ridges the Cholesky can fail. Retry with a small diagonal jitter before giving up.
function _solve_spd!(A::Matrix{Float64}, b::Vector{Float64})
    d0 = diag(A)
    F = cholesky!(Symmetric(A); check=false)          # overwrites A's upper triangle (incl. diagonal)
    issuccess(F) && return F \ b
    B = Matrix(Symmetric(A, :L)); B[diagind(B)] .= d0  # strict lower triangle is untouched = original A
    jit = 1e-10 * max(maximum(abs, diag(B)), 1.0)
    for _ in 1:6
        C = copy(B); C[diagind(C)] .+= jit
        G = cholesky!(Symmetric(C, :L); check=false)
        issuccess(G) && return G \ b
        jit *= 100
    end
    error("W + 2ω·diag(v) is not numerically SPD even with jitter; increase ω.")
end

## ------------------------------------------------------------------ PWLS (one weighted solve)

"""
    pwls_coefs(counts, I0, W, ω; σ2=0.0) -> Vector{Float64}

One-step penalized weighted least squares: solve (W + 2ω·diag(v)) α = p̂ with
v = 1/max(N,1) + σ2. With constant v this is Yun & Panaretos' (W + νI)α = Y with ν = 2ω v.
"""
function pwls_coefs(counts::Matrix{Float64}, I0::Real, W::Symmetric{Float64,Matrix{Float64}}, ω::Real; σ2::Real=0.0)
    p̂ = vec(line_integrals(counts, I0))
    v = 1 ./ max.(vec(counts), 1.0) .+ σ2
    A = Matrix(W)
    A[diagind(A)] .+= 2ω .* v
    return _solve_spd!(A, p̂)
end

function pwls_recons(counts::Matrix{Float64}, I0::Real, back::Array{Float64,3},
                     W::Symmetric{Float64,Matrix{Float64}}, ω::Real; σ2::Real=0.0)::Matrix{Float64}
    M, N = size(counts)
    α = pwls_coefs(counts, I0, W, ω; σ2=σ2)
    return reshape(reshape(back, :, M * N) * α, M, M)
end

## ------------------------------------------------------------------ Poisson-Gaussian KR (Fisher scoring)

# per-ray loss, its derivative, and total objective
_loss(p, Nv, I0, σ2) = σ2 > 0 ? sum(Nv .* p .+ (Nv .+ 1 / σ2) .* log1p.(σ2 .* I0 .* exp.(-p))) :
                                sum(I0 .* exp.(-p) .+ Nv .* p)
_dloss(λ, Nv, σ2) = (Nv .- λ) ./ (1 .+ σ2 .* λ)

# vector/full-matrix core, reused by the cross-validation code
function _pg_newton(Nv::Vector{Float64}, I0::Real, Wf::Matrix{Float64}, ω::Real, σ2::Real;
                    maxit::Int=30, tol::Float64=1e-9, α0=nothing, verbose::Bool=false)
    A = similar(Wf)
    Nc = max.(Nv, 1.0)
    if α0 === nothing
        copyto!(A, Wf); A[diagind(A)] .+= 2ω .* (1 ./ Nc .+ σ2)   # plug-in PWLS start
        α = _solve_spd!(A, -log.(Nc ./ I0))
    else
        α = copy(α0)
    end
    p = Wf * α
    obj(p, α) = _loss(p, Nv, I0, σ2) + ω * dot(α, p)             # αᵀWα = α·p
    Jcur = obj(p, α)
    for it in 1:maxit
        λ = I0 .* exp.(-p)
        r = _dloss(λ, Nv, σ2) .+ 2ω .* α                          # dual residual; ∇J = W r
        rel = norm(r) / (norm(Nv) + 1)
        verbose && @info "PG-Newton" it Jcur rel
        rel < tol && return α
        v = 1 ./ λ .+ σ2
        z = p .+ 1 .- Nv ./ λ
        copyto!(A, Wf); A[diagind(A)] .+= 2ω .* v
        d = _solve_spd!(A, z) .- α
        Wd = Wf * d
        slope = dot(r, Wd)                                        # ∇J·d  (< 0)
        slope < 0 || return α                                     # no descent left (rounding level)
        t = 1.0
        Jnew = Jcur
        while true                                                # Armijo backtracking
            αt = α .+ t .* d
            pt = p .+ t .* Wd
            Jt = obj(pt, αt)
            if Jt <= Jcur + 1e-4 * t * slope || t < 1e-6
                α, p, Jnew = αt, pt, Jt
                break
            end
            t /= 2
        end
        abs(Jcur - Jnew) <= 1e-14 * (abs(Jcur) + 1) && return α  # no further progress possible
        Jcur = Jnew
    end
    verbose && @warn "poisson_coefs: did not reach tol within maxit iterations"
    return α
end

"""
    poisson_coefs(counts, I0, W, ω; σ2=0.0, maxit=30, tol=1e-9, α0=nothing, verbose=false) -> Vector{Float64}

Minimizer of J(α) = Σ ℓ(p) + ω αᵀWα, p = Wα (see header), by damped Fisher scoring / IRLS.
`σ2 = 0` is the pure Poisson problem (exact Newton). Pass `α0` to warm-start.
"""
function poisson_coefs(counts::Matrix{Float64}, I0::Real, W::Symmetric{Float64,Matrix{Float64}}, ω::Real;
                       σ2::Real=0.0, kwargs...)
    return _pg_newton(vec(counts), I0, Matrix(W), ω, σ2; kwargs...)
end

function poisson_recons(counts::Matrix{Float64}, I0::Real, back::Array{Float64,3},
                        W::Symmetric{Float64,Matrix{Float64}}, ω::Real; kwargs...)::Matrix{Float64}
    M, N = size(counts)
    α = poisson_coefs(counts, I0, W, ω; kwargs...)
    return reshape(reshape(back, :, M * N) * α, M, M)
end

## ------------------------------------------------------------------ choosing ν (Gaussian-loss KR)

"""
    ridge_eigen(W) -> (λ, U)

Eigendecomposition W = U diag(λ) Uᵀ (done once; O((MN)^3), ~10-30 s for M=100, N=40).
Afterwards every ν costs O((MN)^2) in `ridge_path_scores`.
"""
function ridge_eigen(W::Symmetric{Float64,Matrix{Float64}})
    F = eigen(W)
    return max.(F.values, 0.0), F.vectors
end

"""
    ridge_path_scores(λ, U, Y, νs; σ=nothing, τ_morozov=1.1)

For kernel ridge  α = (W+νI)⁻¹Y  (hat matrix H = W(W+νI)⁻¹) return, for each ν:
  loocv  = mean( (e_i/(1-H_ii))² )                    leave-one-out CV (exact for ridge)
  gcv    = n‖e‖² / (n - tr H)²                         generalized CV
  resid  = ‖Y - HY‖                                    (compare with τ_morozov·√n·σ: Morozov discrepancy)
  df     = tr H                                        effective degrees of freedom
Both CV scores target prediction of a *new noisy reading at the same ray*, not image RMSE.
"""
function ridge_path_scores(λ::Vector{Float64}, U::Matrix{Float64}, Y::Vector{Float64}, νs; σ=nothing, τ_morozov::Float64=1.1)
    n = length(Y)
    c = U' * Y
    U2 = U .^ 2
    out = (ν=Float64[], loocv=Float64[], gcv=Float64[], resid=Float64[], df=Float64[])
    for ν in νs
        s = λ ./ (λ .+ ν)
        Yhat = U * (s .* c)
        e = Y .- Yhat
        h = U2 * s
        push!(out.ν, ν)
        push!(out.loocv, mean((e ./ (1 .- h)) .^ 2))
        push!(out.gcv, n * sum(abs2, e) / (n - sum(s))^2)
        push!(out.resid, norm(e))
        push!(out.df, sum(s))
    end
    if σ !== nothing   # Morozov: largest ν with residual ≤ τ √n σ
        target = τ_morozov * sqrt(n) * σ
        ok = findall(out.resid .<= target)
        ν_morozov = isempty(ok) ? NaN : maximum(out.ν[ok])
        return merge(out, (ν_morozov=ν_morozov,))
    end
    return out
end

## ------------------------------------------------------------------ hold-out-angle CV (any KR variant)

# angle index of ray r (column-major vec of an M×N sinogram)
_fold_of_ray(r, M, K) = mod(div(r - 1, M), K) + 1

"""
    cv_angle_gaussian(W, Y, M, νs; K=5) -> Vector   (mean held-out squared error per ν)

K-fold CV that holds out whole projections (interleaved angles), i.e. tests generalization to
unseen angles, which is what matters for sparse-view CT. Y = vec(p̂) (column-major, length M·N).
"""
function cv_angle_gaussian(W::Symmetric{Float64,Matrix{Float64}}, Y::Vector{Float64}, M::Int, νs; K::Int=5)
    Wf = Matrix(W); n = length(Y)
    folds = [_fold_of_ray(r, M, K) for r in 1:n]
    score = zeros(length(νs))
    for k in 1:K
        T = findall(folds .== k); S = findall(folds .!= k)
        WSS = Wf[S, S]; WTS = Wf[T, S]
        for (a, ν) in enumerate(νs)
            A = copy(WSS); A[diagind(A)] .+= ν
            α = _solve_spd!(A, Y[S])
            score[a] += sum(abs2, Y[T] .- WTS * α)
        end
    end
    return score ./ n
end

"""
    cv_angle_pg(W, counts, I0, ωs, σ2s; K=5) -> Matrix (length(ωs) × length(σ2s))

Hold-out-angle K-fold CV for the Poisson-Gaussian KR. Held-out score (see RKHS_theory.ipynb, Cross-Validation):
Σ_k [ (p̂_k - p̃_k)² / (2 ṽ_k) + ½ log ṽ_k ] / n,  p̃ = W_TS α_S,  ṽ = e^{p̃}/I0 + σ²,  p̂ = -log(max(N,1)/I0).
Each fit is warm-started from the previous ω on the same fold.
"""
function cv_angle_pg(W::Symmetric{Float64,Matrix{Float64}}, counts::Matrix{Float64}, I0::Real, ωs, σ2s; K::Int=5)
    Wf = Matrix(W); Nv = vec(counts); n = length(Nv); M = size(counts, 1)
    p̂ = vec(line_integrals(counts, I0))
    folds = [_fold_of_ray(r, M, K) for r in 1:n]
    score = zeros(length(ωs), length(σ2s))
    for k in 1:K
        T = findall(folds .== k); S = findall(folds .!= k)
        WSS = Wf[S, S]; WTS = Wf[T, S]
        for (b, σ2) in enumerate(σ2s)
            α = nothing
            for (a, ω) in enumerate(ωs)
                α = _pg_newton(Nv[S], I0, WSS, ω, σ2; α0=α)
                pT = WTS * α
                ṽ = exp.(pT) ./ I0 .+ σ2
                score[a, b] += sum((p̂[T] .- pT) .^ 2 ./ (2 .* ṽ) .+ 0.5 .* log.(ṽ))
            end
        end
    end
    return score ./ n
end

end # module PoissonKR
