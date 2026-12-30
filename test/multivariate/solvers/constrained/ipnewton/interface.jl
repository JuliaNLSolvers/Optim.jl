using Optim, Test, Random
@testset "#711" begin
    # make sure it doesn't try to promote df
    dof = 7

    fun(x) = 0.0
    x0 = fill(0.1, dof)
    df = TwiceDifferentiable(fun, x0)

    lx = fill(-1.2, dof)
    ux = fill(+1.2, dof)
    dfc = TwiceDifferentiableConstraints(lx, ux)

    res = optimize(df, dfc, x0, IPNewton(); autodiff = AutoForwardDiff())
    res = optimize(df, dfc, x0, IPNewton())
end

@testset "#600" begin
    function exponential(x)
        return exp((2.0 - x[1])^2) + exp((3.0 - x[2])^2)
    end

    function exponential_gradient!(storage, x)
        storage[1] = -2.0 * (2.0 - x[1]) * exp((2.0 - x[1])^2)
        storage[2] = -2.0 * (3.0 - x[2]) * exp((3.0 - x[2])^2)
        storage
    end
    function exponential_hessian!(storage, x)
        ForwardDiff.hessian!(storage, exponential, x)
    end

    function exponential_gradient(x)
        storage = similar(x)
        storage[1] = -2.0 * (2.0 - x[1]) * exp((2.0 - x[1])^2)
        storage[2] = -2.0 * (3.0 - x[2]) * exp((3.0 - x[2])^2)
        storage
    end

    initial_x = [0.0, 0.0]
    optimize(exponential, exponential_gradient!, initial_x, BFGS())
    lb = fill(-0.1, 2)
    ub = fill(1.1, 2)
    od = OnceDifferentiable(exponential, initial_x)
    optimize(od, lb, ub, initial_x, IPNewton())
    optimize(od, lb, ub, initial_x, IPNewton(), Optim.Options())
    optimize(exponential, lb, ub, initial_x, IPNewton())
    optimize(exponential, lb, ub, initial_x, IPNewton(), Optim.Options())
    optimize(exponential, exponential_gradient!, lb, ub, initial_x, IPNewton())
    optimize(
        exponential,
        exponential_gradient!,
        lb,
        ub,
        initial_x,
        IPNewton(),
        Optim.Options(),
    )
    optimize(
        exponential,
        exponential_gradient!,
        exponential_hessian!,
        lb,
        ub,
        initial_x,
        IPNewton(),
    )
    optimize(
        exponential,
        exponential_gradient!,
        exponential_hessian!,
        lb,
        ub,
        initial_x,
        IPNewton(),
        Optim.Options(),
    )
    optimize(TwiceDifferentiable(od, initial_x), lb, ub, initial_x)
    optimize(TwiceDifferentiable(od, initial_x), lb, ub, initial_x, Optim.Options())
end

@testset "#1243" begin
    # box bounds with keyword arguments, including scalar bounds, which forward
    # keyword arguments
    f_1243(x) = sum(abs2, x)
    g_1243!(G, x) = (G .= 2 .* x)
    function h_1243!(H, x)
        H .= 0
        for i in eachindex(x)
            H[i, i] = 2
        end
        H
    end
    function fgh_1243!(F, G, H, x)
        G === nothing || g_1243!(G, x)
        H === nothing || h_1243!(H, x)
        F === nothing || return f_1243(x)
        nothing
    end
    lower, upper, x0 = fill(1.0, 5), fill(10.0, 5), fill(6.7, 5)
    results = [
        optimize(f_1243, lower, upper, x0, IPNewton(); autodiff = AutoForwardDiff()),
        optimize(f_1243, 1.0, 10.0, x0, IPNewton()),
        optimize(f_1243, 1.0, 10.0, x0, IPNewton(); autodiff = AutoForwardDiff()),
        optimize(f_1243, g_1243!, lower, upper, x0, IPNewton(); autodiff = AutoForwardDiff()),
        optimize(f_1243, g_1243!, h_1243!, lower, upper, x0, IPNewton(); inplace = true),
        optimize(NLSolversBase.only_fgh!(fgh_1243!), lower, upper, x0, IPNewton()),
    ]
    for res in results
        @test Optim.converged(res)
        @test Optim.minimizer(res) ≈ ones(5) atol = 1e-6
    end
end

@testset "non-terminating line search (αmax -> 0)" begin
    # Density-ratio (KLIEP) problem that used to hang IPNewton: as the barrier
    # parameter μ collapses, a slack/multiplier underflows to 0, `estimate_maxstep`
    # returns `-0/negative == 0`, so the line search saw `α == αmin == 0` and the
    # `while α >= αmin` loop never terminated (`0 >= 0` stays true, `α *= ρ` keeps
    # α at 0). The guard `α > 0` makes the search take a zero step and return.
    Random.seed!(1234)
    σ = 2.0
    b = 10
    euclidsq(x, y) = sum((x[i] - y[i])^2 for i in eachindex(x))
    gramian(xs, ys; σ = 1) = [exp(-euclidsq(x, y) / 2σ^2) for x in xs, y in ys]

    x_nu, x_de = 5randn(100), randn(100)
    x_ba = x_nu[1:b]
    K = gramian(x_nu, x_ba, σ = σ)        # numerator gram matrix, used in objective
    K_de = gramian(x_de, x_ba, σ = σ)
    n_nu, n_de = size(K, 1), size(K_de, 1)

    A = sum(K_de, dims = 1)
    lc = uc = [float(n_de)]
    lx = fill(0.0, b)
    ux = fill(Inf, b)

    f(α) = -sum(log, K * α)
    function ∇f!(g, α)
        p = K * α
        for l = 1:b
            g[l] = -sum(K[j, l] / p[j] for j = 1:n_nu)
        end
        g
    end
    function ∇²f!(h, α)
        p = K * α
        for k = 1:b, l = 1:b
            h[k, l] = sum(view(K, :, k) .* view(K, :, l) ./ p)
        end
        h
    end
    c!(c, α) = c .= A * α
    J!(J, α) = J .= A
    H!(H, α, λ) = H .+= 0

    α₀ = fill(n_de / sum(A), b)
    obj = TwiceDifferentiable(f, ∇f!, ∇²f!, α₀)
    con = TwiceDifferentiableConstraints(c!, J!, H!, lx, ux, lc, uc)

    # The real regression check is that this call returns at all (no hang).
    local res
    elapsed = @elapsed(res = optimize(obj, con, α₀, IPNewton()))
    @test Optim.iterations(res) <= 1000          # terminated within the default iteration cap
    @test isfinite(Optim.minimum(res))
    @test all(isfinite, Optim.minimizer(res))
    # With the fix this converges in well under a second; the previous behaviour
    # was a hang of many minutes. A generous bound still flags a regression.
    @test elapsed < 60
end

@testset "zero-step line search is not convergence" begin
    objective(x) = sum(abs2, x)
    function objective_gradient!(g, x)
        g[1] = 2x[1]
        return g
    end
    function objective_hessian!(H, x)
        H[1, 1] = 2
        return H
    end

    function run_equality(rhs)
        function c!(c, x)
            c[1] = x[1]^2 - rhs
            return c
        end
        function jacobian!(J, x)
            J[1, 1] = 2x[1]
            return J
        end
        function hessian!(H, x, λ)
            H[1, 1] += 2λ[1]
            return H
        end
        x0 = [0.25]
        df = TwiceDifferentiable(objective, objective_gradient!, objective_hessian!, x0)
        dfc = TwiceDifferentiableConstraints(
            c!,
            jacobian!,
            hessian!,
            [-Inf],
            [Inf],
            [0.0],
            [0.0],
        )
        res = optimize(df, dfc, x0, IPNewton())
        c = c!(zeros(1), res.minimizer)
        return res, c[1]
    end

    feasible_res, feasible_c = run_equality(1.0)
    @test Optim.converged(feasible_res)
    @test !feasible_res.stopped_by.ls_failed
    @test abs(feasible_c) < 1e-8
    @test feasible_res.minimizer[1] ≈ 1 atol = 1e-6

    infeasible_res, infeasible_c = run_equality(-1.0)
    @test !Optim.converged(infeasible_res)
    @test infeasible_res.stopped_by.ls_failed
    @test Optim.termination_code(infeasible_res) == Optim.TerminationCode.FailedLinesearch
    @test abs(infeasible_c) > 0.5
end

@testset "IPNewton first-order convergence with a nonzero objective gradient" begin
    function equality_trial(start; infeasible = false)
        f(x) = x[1] + x[1]^2 / 2
        g!(g, x) = (g[1] = 1 + x[1]; g)
        h!(H, x) = (H[1, 1] = 1; H)
        c!(c, x) = (c[1] = infeasible ? x[1]^2 + 1 : x[1]; c)
        j!(J, x) = (J[1, 1] = infeasible ? 2 * x[1] : 1; J)
        ch!(H, x, λ) = (H[1, 1] += infeasible ? 2 * λ[1] : 0; H)
        d = TwiceDifferentiable(f, g!, h!, [start])
        c = TwiceDifferentiableConstraints(
            c!, j!, ch!, [-Inf], [Inf], [0.0], [0.0],
        )
        return Optim.optimize(d, c, [start], IPNewton())
    end

    # At x = 0 the equality multiplier cancels the objective gradient of one.
    stationary = equality_trial(0.0)
    @test Optim.iterations(stationary) == 0
    @test Optim.g_converged(stationary)
    @test iszero(Optim.g_residual(stationary))

    feasible = equality_trial(0.25)
    @test Optim.g_converged(feasible)
    @test abs(only(Optim.minimizer(feasible))) <= Optim.Options().g_abstol
    @test Optim.g_residual(feasible) <= Optim.Options().g_abstol

    impossible = equality_trial(0.25; infeasible = true)
    @test !Optim.g_converged(impossible)
    @test Optim.g_residual(impossible) >= 1
end

@testset "IPNewton resolves the barrier error before first-order convergence" begin
    x0 = [-0.022]
    f(x) = 0.25 - only(x)
    g!(g, x) = fill!(g, -1)
    h!(H, x) = fill!(H, 0)
    objective = TwiceDifferentiable(f, g!, h!, x0)
    constraints = TwiceDifferentiableConstraints([-Inf], [0.0])
    result = Optim.optimize(objective, constraints, x0, IPNewton(μ0 = 2.2e-4))
    # The minimum is at the upper bound. Linear stationarity can be exact
    # while the current barrier iterate still has appreciable objective bias.
    @test Optim.g_converged(result)
    @test only(Optim.minimizer(result)) <= 0
    @test Optim.minimum(result) ≈ 0.25
end

@testset "IPNewton barrier scale near the center of opposite bounds" begin
    x0 = [eps(Float64)]
    f(x) = only(x)
    g!(g, x) = fill!(g, 1)
    h!(H, x) = fill!(H, 0)
    d = TwiceDifferentiable(f, g!, h!, x0)
    c = TwiceDifferentiableConstraints([-1.0], [1.0])
    state = Optim.initial_state(IPNewton(), Optim.Options(), d, c, x0)

    # The signed gradient nearly cancels. The unsigned inverse slacks sum
    # to two, while the objective derivative is one and β is 1/100.
    @test state.μ ≈ 1 / 200
end

@testset "IPNewton stationarity with a binding inequality" begin
    x0 = [0.2, 0.8]
    f(x) = 1_000 + 1_000x[1] + (x[2] - 1)^2 / 2
    g!(g, x) = (g[1] = 1_000; g[2] = x[2] - 1; g)
    h!(H, x) = (fill!(H, 0); H[2, 2] = 1; H)
    c!(c, x) = (c[1] = x[1] + x[2]; c)
    j!(J, x) = fill!(J, 1)
    ch!(H, x, λ) = H
    d = TwiceDifferentiable(f, g!, h!, x0)
    c = TwiceDifferentiableConstraints(c!, j!, ch!, [0.0, -Inf], [Inf, Inf], [1.0], [1.0])
    method = IPNewton()
    options = Optim.Options(allow_f_increases = true, g_abstol = 1.0e-8)
    state = Optim.initial_state(method, options, d, c, x0)
    result = Optim.optimize(d, c, x0, method, options, state)

    # The solution is (0, 1) with bound multiplier 1000 and equality
    # multiplier 0. Check stationarity and complementarity independently.
    x = Optim.minimizer(result)
    λ = only(state.bstate.λx)
    λE = only(state.bstate.λcE)
    @test Optim.g_converged(result)
    @test x ≈ [0.0, 1.0] atol = 1.0e-8
    @test abs(sum(x) - 1) <= 1.0e-8
    @test x[1] >= -1.0e-8
    @test λ >= 0
    @test max(abs(1_000 - λ - λE), abs(x[2] - 1 - λE)) <= 1.0e-8
    @test abs(λ * x[1]) <= 1.0e-8
end
