### Checks for src/KRPG.jl (clean KR / KR-PG).  julia --project=. -t 8 test/test_krpg.jl   (~1 min)
using Test, LinearAlgebra, Random
using Distributions: Poisson
include(joinpath(@__DIR__, "..", "src", "KernelTomoRecons.jl")); include(joinpath(@__DIR__, "..", "src", "KRRays.jl"))
include(joinpath(@__DIR__, "..", "src", "PoissonKR.jl")); include(joinpath(@__DIR__, "..", "src", "IncrementalKR.jl"))
include(joinpath(@__DIR__, "..", "src", "KR3D.jl")); include(joinpath(@__DIR__, "..", "src", "KRPG.jl"))
using .KRRays, .KR3D, .KRPG
const KTR = KernelTomoRecons

rng = MersenneTwister(3)
nA, nD = 16, 24
Φ = sort(rand(rng, nA)) .* π; xd = collect(range(-0.95, 0.95; length=nD))
φ = repeat(Φ; inner=nD); x = repeat(xd; outer=nA); n = length(φ)
γ = 64
W = gram(φ, x, γ)

@testset "Gram matrix" begin
    @test issymmetric(W)
    @test minimum(eigvals(Symmetric(W))) > -1e-10 * maximum(diag(W))
    Wy = Matrix(gram_rays(φ, x, γ; gind=KTR.gind_ker, ginn=KTR.ginn_pr))      # Yun's closed forms (approximate bvncdf)
    @test isapprox(W, Wy; rtol=2e-3)
    @test isapprox(cross_gram(φ[1:40], x[1:40], φ, x, γ), W[1:40, :]; rtol=1e-12)
    # antiparallel description of the same line: (φ + π, -x) ≡ (φ, x)
    @test isapprox(cross_gram([0.3], [0.4], [0.3 + π], [-0.4], γ)[1], cross_gram([0.3], [0.4], [0.3], [0.4], γ)[1]; rtol=1e-12)
end

@testset "rendering matches KRRays (orientation and values)" begin
    α = randn(rng, n); g = collect(range(-1, 1; length=33))
    @test isapprox(render(α, φ, x, γ, g), render_rays(α, φ, x, γ, g, g); rtol=1e-9, atol=1e-12)
end

# data: Poisson counts plus log-domain Gaussian noise on a smooth p (as NoiseGen); pseudo-counts Ñ = N e^{-ε}
p_true = 2.0 .+ 1.5 .* cos.(2 .* x) .* (1 .- x .^ 2); I0 = 500.0
make_data(σ) = (c = [float(rand(rng, Poisson(I0 * exp(-q)))) for q in p_true]; ε = σ .* randn(rng, n);
                (N = c .* exp.(-ε), y = -log.(max.(c, 1.0) ./ I0) .+ ε))

@testset "KR-PG Fisher scoring (σ = $σ)" for σ in (0.0, 0.05)
    d = make_data(σ); ω = 0.3; σ2 = σ^2
    αc = pg_fit(W, d.N, I0, ω, σ2; solver=:chol)
    αp = pg_fit(W, d.N, I0, ω, σ2; solver=:pcg)
    # optimality: the gradient W(ℓ'(p) + 2ωα) vanishes
    p = W * αc; λ = I0 .* exp.(-p); r = (d.N .- λ) ./ (1 .+ σ2 .* λ) .+ 2ω .* αc
    @test norm(W * r) / norm(W * (d.N .- λ)) < 1e-7
    # the fitted line integrals agree between solvers and with the reference implementation PoissonKR (one Cholesky per step)
    pref = W * PoissonKR.poisson_coefs(reshape(d.N, :, 1), I0, Symmetric(W), ω; σ2=σ2)
    @test isapprox(W * αp, p; rtol=1e-8)
    @test isapprox(pref, p; rtol=1e-7)
    # the objective is minimal: random perturbations increase it
    J(a) = nb_loss(W * a, d.N, I0, σ2) + ω * dot(a, W * a)
    @test all(J(αc .+ 1e-3 .* randn(rng, n)) > J(αc) for _ in 1:5)
    # gradient of the loss vs finite differences
    q = randn(rng, n); h = 1e-6
    g_fd = (nb_loss(p .+ h .* q, d.N, I0, σ2) - nb_loss(p .- h .* q, d.N, I0, σ2)) / 2h
    @test isapprox(g_fd, dot((d.N .- λ) ./ (1 .+ σ2 .* λ), q); rtol=1e-5)
end

@testset "cross-validation" begin
    d = make_data(0.05); σ2 = 0.05^2; folds = angle_folds(φ, 4); ωs = [0.1, 0.4, 1.6]
    sc = cv_pg(W, d.N, d.y, I0, ωs, σ2, folds; solver=:chol, tol=1e-10)
    @test isapprox(cv_pg(W, d.N, d.y, I0, ωs, σ2, folds; solver=:pcg, tol=1e-10), sc; rtol=1e-8)
    # same score as IncrementalKR.cv_pg when no count is below 1 (where its clamped log data equal y)
    if all(d.N .>= 1)
        ŷ = -log.(d.N ./ I0)
        @test isapprox(cv_pg(W, d.N, ŷ, I0, ωs, σ2, folds; tol=1e-10), IncrementalKR.cv_pg(W, d.N, I0, ωs, σ2, folds; tol=1e-10); rtol=1e-6)
    end
    νs = [1e-3, 1e-2, 1e-1]
    @test isapprox(cv_kr(W, d.y, νs, folds), IncrementalKR.cv_gauss(W, d.y, νs, folds); rtol=1e-10)
    @test length(unique(folds)) == 4 && all(length(unique(folds[φ .== a])) == 1 for a in Φ)
end

@testset "parameter search" begin
    f(xs) = [(x - 1.3)^2 for x in xs]
    b, D = search_log2(f, [-6.0, -4.0, -2.0]; step=2.0, lo=-20, hi=20)
    @test b == 1.0 && haskey(D, 0.0) && haskey(D, 2.0)          # extended rightwards, then refined by ±1
    @test gamma_max(1 / 64) == 2048
end
