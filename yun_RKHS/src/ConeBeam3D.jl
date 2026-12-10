### Cone-beam ray geometry for KR3D (bd blkMgc-8eq). KR3D's Gram matrix, generators and phantom projections take each ray
# as its own chord (closest point a to the origin, direction u, half-length h), so a new geometry only needs new rays.
# Circular orbit: the source moves on the circle of radius Rs in the plane z = 0; each view shines through a virtual flat
# detector through the origin, ⊥ to the central ray, with a P × P pixel grid on [-1, 1]² (scaled at the origin).
# Usage: include after KR3D.jl;  R = cone_rays(nviews, P; Rs=3.0)  ->  KR3D.Rays3D (R.dir = view index, R.x = pixel coords).
module ConeBeam3D
using LinearAlgebra
using ..KR3D: Rays3D
export cone_rays, source_positions

"Source positions on the circular orbit: 3 × nviews, angles β_k = 2π(k-1)/nviews."
source_positions(nviews::Int, Rs::Real) = reduce(hcat, [Rs .* [cos(β), sin(β), 0.0] for β in 2π .* (0:nviews-1) ./ nviews])

"""
    cone_rays(nviews, P; Rs=3.0, rmax=0.98) -> Rays3D

Rays from each source position s through the pixel centres q = x₁e₁ + x₂e₂ of the virtual detector (plane through the origin
⊥ s; e₂ = z-axis). Keeps rays whose closest approach to the origin is |a| ≤ rmax (so the chord through the unit ball has
length 2h, h = √(1-|a|²)). Unlike parallel beam, the rays of one view all have different directions.
"""
function cone_rays(nviews::Int, P::Int; Rs::Real=3.0, rmax::Real=0.98)
    g = [-1 + (2k - 1) / P for k in 1:P]; S = source_positions(nviews, Rs)
    us, as, hs, ds, xs = Vector{Float64}[], Vector{Float64}[], Float64[], Int[], Vector{Float64}[]
    for v in 1:nviews
        s = S[:, v]; e2 = [0.0, 0.0, 1.0]; e1 = normalize(cross(e2, s))
        for x2 in g, x1 in g
            u = normalize(x1 .* e1 .+ x2 .* e2 .- s)
            a = s .- (s ⋅ u) .* u                        # closest point of the line to the origin (a ⊥ u)
            r2 = a ⋅ a
            r2 <= rmax^2 || continue
            push!(us, u); push!(as, a); push!(hs, √(1 - r2)); push!(ds, v); push!(xs, [x1, x2])
        end
    end
    return Rays3D(reduce(hcat, us), reduce(hcat, as), hs, ds, reduce(hcat, xs))
end

end # module
