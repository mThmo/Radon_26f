# Checks for the Poisson-Gaussian extension (PoissonKR.jl, NoiseGen.jl).
# Run from yun_RKHS:   julia --project=. test/test_poissonkr.jl      (~1 min, tiny 16×16 problem)
using Test, LinearAlgebra, Random, Statistics
using Distributions: NegativeBinomial, logpdf

const SRC = joinpath(dirname(@__DIR__), "src")
include(joinpath(SRC, "KernelTomoRecons.jl")); include(joinpath(SRC, "PhantomImage.jl"))
include(joinpath(SRC, "PoissonKR.jl"));         include(joinpath(SRC, "NoiseGen.jl"))
using .KernelTomoRecons, .MyPhantomTestImg, .PoissonKR, .NoiseGen
const PK = PoissonKR

M, N, γ, I0 = 16, 8, 2^8, 200.0
Random.seed!(1); ang = sort(rand(N)) .* pi
W = thrd_gweight(M, ang, γ); Wf = Matrix(W)
# a smooth non-negative sinogram from a known coefficient vector, so the test needs no Python/skimage
αtrue = abs.(randn(M * N)) ./ 50; p0 = reshape(max.(Wf * αtrue, 0.0), M, N)
p0 .*= 4 / maximum(p0)

J(α, Nv, ω, σ2) = PK._loss(Wf * α, Nv, I0, σ2) + ω * dot(α, Wf * α)
resid(α, Nv, ω, σ2) = (λ = I0 .* exp.(-(Wf * α)); PK._dloss(λ, Nv, σ2) .+ 2ω .* α)   # ∇J = W * resid

@testset "Poisson-Gaussian KR" begin
    ns = noisy_sinogram(p0; I0=I0, σ=0.1, p_max=4.0, rng=MersenneTwister(3))
    Nv = vec(ns.pseudo)

    @testset "gradient of J (finite differences), σ²=$σ2" for σ2 in (0.0, 0.05)
        α = randn(M * N) ./ 100; d = randn(M * N); h = 1e-6; ω = 0.1
        fd = (J(α .+ h .* d, Nv, ω, σ2) - J(α .- h .* d, Nv, ω, σ2)) / (2h)
        @test isapprox(fd, dot(Wf * resid(α, Nv, ω, σ2), d); rtol=1e-5)
    end

    @testset "solver reaches the fixed point 2ωα = (λ-N)/(1+σ²λ), σ²=$σ2" for σ2 in (0.0, 0.01, 0.1)
        ω = 2.0^-4
        α = poisson_coefs(ns.pseudo, I0, W, ω; σ2=σ2, tol=1e-11)
        @test norm(resid(α, Nv, ω, σ2)) / norm(Nv) < 1e-7
    end

    @testset "σ² → 0 is continuous" begin
        a0 = poisson_coefs(ns.pseudo, I0, W, 0.1; σ2=0.0, tol=1e-12)
        a1 = poisson_coefs(ns.pseudo, I0, W, 0.1; σ2=1e-9, tol=1e-12)
        @test norm(Wf * (a0 - a1)) / norm(Wf * a0) < 1e-5
    end

    @testset "PWLS with constant weights = Yun's ridge (3.12) with ν = 2ωv" begin
        c = 50.0; counts = fill(c, M, N); ω = 0.3; σ2 = 0.02
        αp = pwls_coefs(counts, I0, W, ω; σ2=σ2)
        Y = line_integrals(counts, I0); ν = 2ω * (1 / c + σ2)
        @test αp ≈ (Wf + ν * I) \ vec(Y)
    end

    @testset "loss = negative-binomial NLL (mean λ, size 1/σ²) up to a constant" begin
        σ2 = 0.05; r = 1 / σ2
        for n in (0, 3, 40)
            nll(p) = (λ = I0 * exp(-p); -logpdf(NegativeBinomial(r, r / (r + λ)), n))
            ours(p) = PK._loss([p], [float(n)], I0, σ2)
            @test (ours(1.0) - ours(3.0)) ≈ (nll(1.0) - nll(3.0)) rtol = 1e-9
        end
    end

    @testset "NoiseGen: zeros kept, variance ≈ e^p/I0 + σ²" begin
        @test any(ns.counts .== 0) || minimum(I0 .* exp.(-ns.p)) > 5      # zeros appear when λ is small
        @test all(ns.pseudo[ns.counts .== 0] .== 0)
        @test all(isfinite, ns.y)
        q = 2.0; σ = 0.1; flat = fill(q, 200, 200)
        nf = noisy_sinogram(flat; I0=1000.0, σ=σ, p_max=q, rng=MersenneTwister(5))
        @test isapprox(var(nf.y), exp(q) / 1000 + σ^2; rtol=0.05)
        @test isapprox(mean(nf.pseudo), 1000 * exp(-q) * exp(σ^2 / 2); rtol=0.02)   # E[e^{-ε}] = e^{σ²/2}
    end

    @testset "CV runs and prefers the true σ² over far-off values" begin
        cv = cv_angle_pg(W, ns.pseudo, I0, [2.0^-6, 2.0^-3], [1e-4, 1e-2, 1.0]; K=4)
        @test all(isfinite, cv)
        @test argmin(vec(minimum(cv; dims=1))) != 3                          # σ²=1 (σ=1) should not win when σ=0.1
    end
end
