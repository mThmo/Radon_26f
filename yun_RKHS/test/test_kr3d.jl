### Checks for src/KR3D.jl: closed forms against brute-force numerical integration.  julia --project=. -t 8 test/test_kr3d.jl
using Test, LinearAlgebra, Random
using SpecialFunctions: erf
include(joinpath(@__DIR__, "..", "src", "KernelTomoRecons.jl")); include(joinpath(@__DIR__, "..", "src", "KR3D.jl"))
using .KR3D
const KTR = KernelTomoRecons

simpson(f, a, b, n) = (h = (b - a) / n; h / 3 * (f(a) + f(b) + 4sum(f(a + (2i - 1) * h) for i in 1:n÷2) + 2sum(f(a + 2i * h) for i in 1:n÷2-1)))
Φ(x) = 0.5 * (1 + erf(x / √2))
bvn_ref(p, q, r) = simpson(x -> exp(-x^2 / 2) / √(2π) * Φ((q - r * x) / √(1 - r^2)), -12.0, max(p, -12.0), 20000)
gram_ref(a1, u1, h1, a2, u2, h2, γ; n=1200) =
    simpson(s -> simpson(t -> exp(-γ * sum(abs2, a1 .+ s .* u1 .- a2 .- t .* u2)), -h2, h2, n), -h1, h1, n)
gen_ref(z, a, u, h, γ) = simpson(t -> exp(-γ * sum(abs2, z .- a .- t .* u)), -h, h, 4000)

rng = MersenneTwister(7)
randdir() = normalize(randn(rng, 3))
function randray()
    u = randdir(); e1, e2 = KR3D.detector_basis(u); r = 0.95 * √rand(rng); θ = 2π * rand(rng)
    a = r * cos(θ) .* e1 .+ r * sin(θ) .* e2
    return a, u, √(1 - r^2)
end

@testset "bivariate normal CDF (Genz)" begin
    for (p, q, r) in [(0.3, -0.5, 0.2), (1.0, 2.0, 0.6), (-1.5, 0.4, 0.9), (0.5, 0.5, 0.97), (-0.7, 1.2, -0.5), (2.0, -1.0, -0.95), (0.0, 0.0, 0.0)]
        @test isapprox(KR3D.bvncdf(p, q, r), bvn_ref(p, q, r); atol=1e-9)
    end
end

@testset "Gram entries vs quadrature" begin
    for γ in (8.0, 64.0)
        for _ in 1:6
            a1, u1, h1 = randray(); a2, u2, h2 = randray()
            ref = gram_ref(a1, u1, h1, a2, u2, h2, γ)
            @test isapprox(KR3D.gram_entry(a1, u1, h1, a2, u2, h2, γ), ref; rtol=1e-6, atol=1e-10)
        end
        # parallel and antiparallel rays
        a1, u1, h1 = randray(); e1, e2 = KR3D.detector_basis(u1); a2 = 0.3 .* e1 .- 0.2 .* e2; h2 = √(1 - sum(abs2, a2))
        ref = gram_ref(a1, u1, h1, a2, u1, h2, γ)
        @test isapprox(KR3D.gram_entry(a1, u1, h1, a2, u1, h2, γ), ref; rtol=1e-6)
        @test isapprox(KR3D.gram_entry(a1, u1, h1, a2, -u1, h2, γ), ref; rtol=1e-6)
    end
end

@testset "reduces to Yun's 2D formulas for rays in a plane" begin
    γ = 20
    for (x1, x2, ϕ1, ϕ2) in [(0.5, 0.3, 0.0, 0.1), (-0.2, 0.6, 0.4, 1.9), (0.7, -0.1, 2.5, 0.3)]
        # Yun: angle ϕ has direction (-sin ϕ, cos ϕ) and detector axis (cos ϕ, sin ϕ) in the plane (any consistent choice works)
        u(ϕ) = [-sin(ϕ), cos(ϕ), 0.0]; e(ϕ) = [cos(ϕ), sin(ϕ), 0.0]
        w3 = KR3D.gram_entry(x1 .* e(ϕ1), u(ϕ1), √(1 - x1^2), x2 .* e(ϕ2), u(ϕ2), √(1 - x2^2), Float64(γ))
        # exact against quadrature; KTR's Tsay-Ke bvncdf is an approximation (observed relative gap ≤ 1e-3)
        @test isapprox(w3, gram_ref(x1 .* e(ϕ1), u(ϕ1), √(1 - x1^2), x2 .* e(ϕ2), u(ϕ2), √(1 - x2^2), Float64(γ)); rtol=1e-6)
        @test isapprox(w3, KTR.ginn_pr(x1, x2, ϕ1, ϕ2, γ); rtol=2e-3)
        @test isapprox(KR3D.gram_entry(x1 .* e(ϕ1), u(ϕ1), √(1 - x1^2), x2 .* e(ϕ1), u(ϕ1), √(1 - x2^2), Float64(γ)),
                       KTR.gind_ker(x1, x2, γ); rtol=1e-10)
    end
end

@testset "generator vs quadrature" begin
    for γ in (8.0, 64.0), _ in 1:5
        a, u, h = randray(); z = 0.8 .* normalize(randn(rng, 3)) .* rand(rng)
        @test isapprox(KR3D.gen(z..., a, u, h, γ, √γ), gen_ref(z, a, u, h, γ); rtol=1e-7, atol=1e-12)
    end
end

@testset "ellipsoid line integrals vs sampling" begin
    E = shepp3d(); R = make_rays(fib_directions(3), 6)
    y = project_ellipsoids(E, R)
    for k in 1:5:length(R)
        n = 40_000; ts = range(-R.h[k], R.h[k]; length=n); dt = step(ts)
        s = 0.0
        for t in ts, e in E
            p = (e.Rm' * (R.a[:, k] .+ t .* R.u[:, k] .- e.c)) ./ e.ax
            p ⋅ p <= 1 && (s += e.ρ * dt)
        end
        @test isapprox(y[k], s; atol=2e-4)
    end
end

@testset "Gram matrix is symmetric positive semidefinite" begin
    R = make_rays(fib_directions(6), 8)
    W = gram3d(R, 32.0)
    @test issymmetric(W)
    @test minimum(eigvals(Symmetric(W))) > -1e-10 * maximum(diag(W))
    @test isapprox(gram3d(R, R, 32.0), W; rtol=1e-12)
end
