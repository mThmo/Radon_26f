module PoissonKR
# Poisson (shot-noise) extension of Yun & Panaretos' kernel reconstruction (KR).
# Companion to src/KernelTomoRecons.jl: takes the same W = thrd_gweight(...) and
# back = thrd_gbckproj(...) objects, and uses the same unit-ball sinogram scaling
# (sino_scaled = skimage radon output ./ div(M, 2), so line integrals p are roughly 0..5).
#
# Model:  counts[j,i] ~ Poisson(λ),  λ = I0 * exp(-p[j,i]),   p = W α
# Penalized negative log-likelihood (see poisson_normal_equations.tex):
#     J(α) = Σ [ I0 e^{-p} + N p ] + (τ/2) αᵀ W α
# Newton / IRLS step:   (W + τ diag(1/λ)) α_new = z,   z = p + 1 - N/λ
# Fixed point:          τ α = λ - N
#
# NOTE: thrd_gweight returns Symmetric(W) whose parent array only holds the UPPER triangle
# (lower blocks are zero). Never use parent(W); always use Matrix(W) or W * v.

using LinearAlgebra
using Random
using Statistics: mean
using Distributions: Poisson

export poisson_sinogram, line_integrals
export pwls_coefs, pwls_recons
export poisson_coefs, poisson_recons
export ridge_eigen, ridge_path_scores
export cv_angle_gaussian, cv_angle_poisson

## ------------------------------------------------------------------ data

"""
    poisson_sinogram(sino_scaled, I0; rng) -> Matrix{Float64}

Photon counts N ~ Poisson(I0 * exp(-p)) for a unit-ball-scaled sinogram `sino_scaled`.
`I0` = incident photons per ray (same for all rays).
"""
function poisson_sinogram(sino_scaled::Matrix{Float64}, I0::Real; rng=Random.default_rng())
    λ = I0 .* exp.(-sino_scaled)
    return [float(rand(rng, Poisson(l))) for l in λ]
end

"""
    line_integrals(counts, I0) -> Matrix{Float64}

Noisy line integrals p̂ = -log(max(N,1)/I0) (zero counts clamped to 1 photon).
"""
line_integrals(counts::Matrix{Float64}, I0::Real) = -log.(max.(counts, 1.0) ./ I0)

## ------------------------------------------------------------------ linear algebra helper

function _solve_spd!(A::Matrix{Float64}, b::Vector{Float64})
    try
        return cholesky!(Symmetric(A)) \ b      # overwrites A
    catch e
        e isa PosDefException || rethrow()
        error("W + τ·diag(v) is not numerically SPD (bvncdf is an approximation); increase τ.")
    end
end

## ------------------------------------------------------------------ PWLS (one weighted solve)

"""
    pwls_coefs(counts, I0, W, τ; σe=0.0) -> Vector{Float64}

One-step penalized weighted least squares: solve (W + τ·diag(v)) α = p̂ with
v = 1/max(N,1) + σe²  (delta-method variance of p̂ plus Gaussian read noise σe, in line-integral units).
With constant v this is exactly Yun & Panaretos' (W + νI)α = Y with ν = τ v.
"""
function pwls_coefs(counts::Matrix{Float64}, I0::Real, W::Symmetric{Float64,Matrix{Float64}}, τ::Real; σe::Real=0.0)
    p̂ = vec(line_integrals(counts, I0))
    v = 1 ./ max.(vec(counts), 1.0) .+ σe^2
    A = Matrix(W)
    A[diagind(A)] .+= τ .* v
    return _solve_spd!(A, p̂)
end

function pwls_recons(counts::Matrix{Float64}, I0::Real, back::Array{Float64,3},
                     W::Symmetric{Float64,Matrix{Float64}}, τ::Real; σe::Real=0.0)::Matrix{Float64}
    M, N = size(counts)
    α = pwls_coefs(counts, I0, W, τ; σe=σe)
    return reshape(reshape(back, :, M * N) * α, M, M)
end

## ------------------------------------------------------------------ exact Poisson KR (Newton)

# vector/full-matrix core, reused by the cross-validation code
function _poisson_newton(Nv::Vector{Float64}, I0::Real, Wf::Matrix{Float64}, τ::Real;
                         maxit::Int=25, tol::Float64=1e-9, α0=nothing, verbose::Bool=false)
    A = similar(Wf)
    Nc = max.(Nv, 1.0)
    if α0 === nothing
        copyto!(A, Wf); A[diagind(A)] .+= τ ./ Nc               # plug-in PWLS start
        α = _solve_spd!(A, -log.(Nc ./ I0))
    else
        α = copy(α0)
    end
    p = Wf * α
    obj(p, α) = sum(I0 .* exp.(-p) .+ Nv .* p) + 0.5 * τ * dot(α, p)   # αᵀWα = α·p
    Jcur = obj(p, α)
    for it in 1:maxit
        λ = I0 .* exp.(-p)
        r = Nv .- λ .+ τ .* α                                    # dual residual; ∇J = W r
        rel = norm(r) / (norm(Nv) + 1)
        verbose && @info "Newton" it Jcur rel
        rel < tol && return α
        z = p .+ 1 .- Nv ./ λ
        copyto!(A, Wf); A[diagind(A)] .+= τ ./ λ
        d = _solve_spd!(A, z) .- α
        Wd = Wf * d
        slope = dot(Wf * r, d)                                   # ∇J·d  (≤ 0)
        t = 1.0
        while true                                               # Armijo backtracking
            αt = α .+ t .* d
            pt = p .+ t .* Wd
            Jt = obj(pt, αt)
            if Jt <= Jcur + 1e-4 * t * slope || t < 1e-6
                α, p, Jcur = αt, pt, Jt
                break
            end
            t /= 2
        end
    end
    @warn "poisson_coefs: Newton did not reach tol within maxit iterations"
    return α
end

"""
    poisson_coefs(counts, I0, W, τ; maxit=25, tol=1e-9, α0=nothing, verbose=false) -> Vector{Float64}

Minimizer of J(α) = Σ[I0 e^{-(Wα)} + N (Wα)] + (τ/2) αᵀWα by damped Newton (IRLS).
Pass `α0` to warm-start (e.g. from the previous τ).
"""
function poisson_coefs(counts::Matrix{Float64}, I0::Real, W::Symmetric{Float64,Matrix{Float64}}, τ::Real; kwargs...)
    return _poisson_newton(vec(counts), I0, Matrix(W), τ; kwargs...)
end

function poisson_recons(counts::Matrix{Float64}, I0::Real, back::Array{Float64,3},
                        W::Symmetric{Float64,Matrix{Float64}}, τ::Real; kwargs...)::Matrix{Float64}
    M, N = size(counts)
    α = poisson_coefs(counts, I0, W, τ; kwargs...)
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
    cv_angle_poisson(W, counts, I0, τs; K=5) -> Vector   (mean held-out Poisson negative log-likelihood per ray)
"""
function cv_angle_poisson(W::Symmetric{Float64,Matrix{Float64}}, counts::Matrix{Float64}, I0::Real, τs; K::Int=5)
    Wf = Matrix(W); Nv = vec(counts); n = length(Nv); M = size(counts, 1)
    folds = [_fold_of_ray(r, M, K) for r in 1:n]
    score = zeros(length(τs))
    for k in 1:K
        T = findall(folds .== k); S = findall(folds .!= k)
        WSS = Wf[S, S]; WTS = Wf[T, S]
        for (a, τ) in enumerate(τs)
            α = _poisson_newton(Nv[S], I0, WSS, τ)
            pT = WTS * α
            score[a] += sum(I0 .* exp.(-pT) .+ Nv[T] .* pT)
        end
    end
    return score ./ n
end

end # module PoissonKR
