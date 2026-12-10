### Light checks for src/ConeBeam3D.jl.  julia --project=. test/test_cone3d.jl
using Test, LinearAlgebra
include(joinpath(@__DIR__, "..", "src", "KR3D.jl")); include(joinpath(@__DIR__, "..", "src", "ConeBeam3D.jl"))
using .KR3D, .ConeBeam3D
@testset "cone-beam rays" begin
    R = cone_rays(6, 10); S = source_positions(6, 3.0)
    for k in 1:length(R)
        a, u, s = R.a[:, k], R.u[:, k], S[:, R.dir[k]]
        @test abs(norm(u) - 1) < 1e-12 && abs(a ⋅ u) < 1e-12           # unit direction, a ⊥ u
        @test norm(cross(s .- a, u)) < 1e-10                             # the line passes through its source
        @test isapprox(R.h[k]^2 + a ⋅ a, 1; atol=1e-12)                  # chord endpoints on the unit sphere
    end
    v1 = findall(==(1), R.dir); @test length(unique(eachcol(R.u[:, v1]))) == length(v1)   # all directions differ in a view
    W = gram3d(R, 16.0); @test issymmetric(W) && minimum(eigvals(Symmetric(W))) > -1e-10 * maximum(diag(W))
end
