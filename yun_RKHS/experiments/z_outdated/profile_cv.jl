### Profile of the PG-KR hold-out-projection CV (bd blkMgc-dc6.2) ###
# Run from yun_RKHS:  julia --project=. -t 8 experiments/profile_cv.jl [M N]   (default 128 64 = the akr_benchmark base scan)
# Times, for one γ: the Gram matrix; per (fold, ω): PWLS Cholesky, Fisher scoring by PCG (iterations), and the alternatives
# (a) Fisher scoring with one direct Cholesky per step, (b) the PWLS one-step surrogate (no Fisher iterations).
using LinearAlgebra, Random, Printf, Statistics
const SRC = joinpath(dirname(@__DIR__), "src")
include(joinpath(SRC, "KernelTomoRecons.jl")); include(joinpath(SRC, "NoiseGen.jl"))
include(joinpath(SRC, "KRRays.jl")); include(joinpath(SRC, "IncrementalKR.jl"))
using .KernelTomoRecons, .NoiseGen, .KRRays, .IncrementalKR
const KTR = KernelTomoRecons
const IKR = IncrementalKR

M = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 128
N = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 64
I0 = 4096.0; σ = 0.04; γ = 2^12; K = 3; ωs = 2.0 .^ (-4:2:4)
rng = MersenneTwister(1); Φ = sort(rand(rng, N)) .* pi
xs = [-1 + (j - 1) / div(M, 2) for j in 1:M]
φ = repeat(Φ; inner=M); x = repeat(xs; outer=N)
p = [sl_projection(a, b) for (a, b) in zip(φ, x)]
ns = noisy_sinogram(reshape(p, :, 1); I0=I0, σ=σ, rng=MersenneTwister(2)); Nc = vec(ns.pseudo)
folds = angle_folds(φ, K)
@printf("n = %d rays, %d threads, BLAS threads %d\n", length(φ), Threads.nthreads(), BLAS.get_num_threads())

tg = @elapsed W = Matrix(gram_rays(φ, x, γ; gind=KTR.gind_ker, ginn=KTR.ginn_pr))
@printf("Gram matrix: %.1f s\n", tg)

k = 1; T = findall(==(k), folds); S = findall(!=(k), folds); WTS = W[T, S]
p̂ = -log.(max.(Nc, 1.0) ./ I0)
score(α) = (pT = WTS * α; ṽ = exp.(pT) ./ I0 .+ σ^2; mean((p̂[T] .- pT) .^ 2 ./ (2 .* ṽ) .+ 0.5 .* log.(ṽ)))
tc = @elapsed st = KRState(view(W, S, S), Nc[S], I0, ωs[1], σ^2)
@printf("fold 1: n_S = %d; first KRState (copy + Cholesky + PWLS solve) %.2f s\n", length(S), tc)
WSS = Matrix(view(W, S, S)); NS = Nc[S]
if get(ENV, "KR_PROFILE_PARTS", "1") == "1"; for (a, ω) in enumerate(ωs)
    t1 = a > 1 ? @elapsed(set_omega!(st, ω)) : 0.0
    st0 = deepcopy(st.α)
    t2 = @elapsed ((it, cg) = fit!(st; tol=1e-7))
    sfull = score(st.α)
    # (a) direct Fisher: one Cholesky per step
    t3 = @elapsed begin
        α = copy(st0); A = similar(WSS)
        for _ in 1:30
            pp = WSS * α; λ = I0 .* exp.(-pp)
            r = (NS .- λ) ./ (1 .+ σ^2 .* λ) .+ 2ω .* α
            norm(r) / (norm(NS) + 1) < 1e-7 && break
            copyto!(A, WSS); A[diagind(A)] .+= 2ω .* (1 ./ λ .+ σ^2)
            α = cholesky!(Symmetric(A, :L)) \ (pp .+ 1 .- NS ./ λ)     # undamped (enough for timing)
        end
    end
    # (b) PWLS surrogate: the PWLS solution itself (no Fisher iterations)
    t4 = @elapsed (L = IKR._Lv(st); αp = L' \ (L \ p̂[S]))
    @printf("ω=2^%+d: set_omega! %.2f s | fit! %.2f s (%d Fisher, %d CG) | direct Fisher %.2f s | PWLS solve %.3f s | score full %.5f PWLS %.5f\n",
            log2(ω), t1, t2, it, cg, t3, t4, sfull, score(αp))
end; end
# one PCG iteration's parts
v = rand(length(S)); L = IKR._Lv(st); Ws = Symmetric(IKR._Wv(st))
tmv = @elapsed(for _ in 1:5; Ws * v; end) / 5; ttr = @elapsed(for _ in 1:5; L' \ (L \ v); end) / 5
@printf("one matvec %.3f s | one pair of triangular solves %.3f s
", tmv, ttr)

## end-to-end tuning: old (full ω grid per γ, tol 1e-7) vs warm-started ω grids, and a looser CV tolerance
if get(ENV, "KR_PROFILE_TUNE", "1") == "1"
    gramfn(g) = Matrix(gram_rays(φ, x, g; gind=KTR.gind_ker, ginn=KTR.ginn_pr))
    for (name, kw) in [("old: full grid, tol 1e-7", (; warm=false, tol=1e-7)), ("warm, tol 1e-7", (; warm=true, tol=1e-7)),
                       ("warm, tol 1e-5", (; warm=true, tol=1e-5))]
        nev = Ref(0); cnt(l, lb, s) = (nev[] += 1)
        t = @elapsed ((γb, ωb, info) = tune_pg(gramfn, Nc, I0, σ^2, folds; verbose=cnt, kw...))
        nω = sum(length(D) for D in values(info.ωscores))
        @printf("%-26s %6.1f s | γ = 2^%.1f, ω = 2^%.1f | %d γ values, %d (γ, ω) evaluations\n", name, t, info.log2γ, info.log2ω, nev[], nω)
    end
end
