import LinearAlgebra: Symmetric, eigmin

@testset "Fminbox" begin
    # Quadratic objective function
    # For (A*x-b)^2/2
    function quadratic!(g, x, A, b)
        AtAx = A'A * x
        v = dot(x, AtAx) / 2 - dot(b' * A, x)
        if g !== nothing
            g .= AtAx .- A'b
        end
        return v
    end

    Random.seed!(1)
    N = 8
    boxl = 2.0
    # Generate a problem where the bounds-free solution lies outside of the chosen box
    function find_outbox(N, limit)
        outbox = false
        while !outbox
            # Random least squares problem
            A = randn(N, N)
            b = randn(N)
            # Useful calculation that can be re-used
            # Random starting point
            initial_x = A \ b

            # The objective
            funcg! = (g, x) -> quadratic!(g, x, A, b)
            g = similar(initial_x)
            funcg!(g, initial_x)
            # Find the minimum
            _objective = OnceDifferentiable(
                x -> funcg!(nothing, x),
                (g, x) -> funcg!(g, x),
                funcg!,
                initial_x,
            )
            results = optimize(_objective, initial_x, ConjugateGradient())
            @test Optim.converged(results)
            results = optimize(_objective, Optim.minimizer(results), ConjugateGradient())  # restart to ensure high-precision convergence
            @test Optim.converged(results)
            opt_x = Optim.minimizer(results)
            @test norm(g) < 1e-4
            if any(t -> abs(t) > boxl, opt_x)
                return _objective, A, b
            end
        end
        nothing
    end
    _objective, A, b = find_outbox(N, boxl)
    # fminbox
    l = fill(-boxl, N)
    u = fill(boxl, N)
    initial_x = (rand(N) .- 0.5) .* boxl

    # Evaluate the same quadratic relative to a point near the box minimum
    # to avoid subtracting large terms when GradientDescent takes small steps.
    anchor = A \ b
    anchor_index = argmax(abs.(anchor))
    free_at_anchor = setdiff(1:N, (anchor_index,))
    anchor[anchor_index] = clamp(anchor[anchor_index], l[anchor_index], u[anchor_index])
    anchor[free_at_anchor] = A[:, free_at_anchor] \ (b - A[:, anchor_index] * anchor[anchor_index])
    hessian = A'A
    anchor_gradient = A' * (A * anchor - b)
    function centered_quadratic!(g, x)
        displacement = x - anchor
        Hd = hessian * displacement
        if g !== nothing
            g .= Hd .+ anchor_gradient
        end
        return dot(displacement, Hd) / 2 + dot(anchor_gradient, displacement)
    end
    gd_objective = OnceDifferentiable(
        x -> centered_quadratic!(nothing, x), centered_quadratic!, centered_quadratic!, initial_x,
    )

    for (method, default_gd) in (
            (Fminbox(ConjugateGradient()), false),
            (Fminbox(GradientDescent()), true),
            (Fminbox(GradientDescent(); mufactor = 0.01), false),
            (Fminbox(LBFGS()), false),
            (Fminbox(BFGS()), false),
        )
        debug_printing && printstyled("Solver: ", summary(method.method), "\n", color = :green)
        results = optimize(default_gd ? gd_objective : _objective, l, u, initial_x, method)
        test_summary(results, "Fminbox with $(summary(method.method))")
        opt_x = Optim.minimizer(results)
        if default_gd
            # The default schedule can exhaust the line search at the objective's rounding floor.
            @test Optim.converged(results) ||
                (
                Optim.termination_code(results) == Optim.TerminationCode.FailedLinesearch &&
                    Optim.g_residual(results) > Optim.g_abstol(results)
            )

            setprecision(256) do
                # Infer a candidate active set, then certify it independently with the KKT conditions.
                H, rhs = BigFloat.(A)' * BigFloat.(A), BigFloat.(A)' * BigFloat.(b)
                trial = opt_x - (H * opt_x - rhs)
                active = findall(t -> abs(t) >= boxl, trial)
                free = setdiff(1:N, active)
                reference = clamp.(trial, -boxl, boxl)
                reference[free] = H[free, free] \ (rhs[free] - H[free, active] * reference[active])
                gradient = H * reference - rhs
                @test all(-boxl .<= reference .<= boxl)
                @test all(reference[active] .* gradient[active] .<= 0)
                @test norm(gradient[free], Inf) < big"1e-70"

                displacement = BigFloat.(opt_x) - reference
                gap = dot(gradient, displacement) + dot(displacement, H * displacement) / 2
                optimum = dot(reference, H * reference) / 2 - dot(rhs, reference)
                # The budget is on the objective scale of the eight-variable quadratic.
                objective_budget = 256 * eps(Float64(abs(optimum)))
                curvature = eigmin(Symmetric(A'A))
                @test all(l .<= opt_x .<= u)
                @test 0 <= gap <= objective_budget
                @test norm(displacement, Inf) <= sqrt(2 * objective_budget / curvature)
            end
        else
            @test Optim.converged(results)
        end
        NLSolversBase.gradient!(_objective, opt_x)
        g = NLSolversBase.gradient(_objective)
        # check first-order constrained optimality conditions
        for i = 1:N
            @test abs(g[i]) < 3e-3 ||
                  (opt_x[i] < -boxl + 1e-3 && g[i] > 0) ||
                  (opt_x[i] > boxl - 1e-3 && g[i] < 0)
        end
    end

    # Throw ArgumentError when initial guess is outside the box
    @test_throws ArgumentError optimize(_objective, l, u, 2u, Fminbox(GradientDescent()))

    # tests for #180
    results = optimize(
        _objective,
        l,
        u,
        initial_x,
        Fminbox(),
        Optim.Options(outer_iterations = 2),
    )
    @test Optim.iterations(results) == 2
    @test Optim.minimum(results) == _objective.f(Optim.minimizer(results))


    # Warn when initial condition is not in the interior of the box
    initial_x = rand([-1, 1], N) * boxl
    @test_logs (
        :warn,
        "Initial position cannot be on the boundary of the box. Moving elements to the interior.\nElement indices affected: [1, 2, 3, 4, 5, 6, 7, 8]",
    ) optimize(_objective, l, u, initial_x, Fminbox(), Optim.Options(outer_iterations = 1))

    # might fail if changes are made to Optim.jl
    # TODO: come up with a better test
    #results = Optim.optimize(_objective, initial_x, l, u, Fminbox(); optimizer_o = Optim.Options(iterations = 2))
    #@test Optim.iterations(results) == 470
    @testset "simple input" begin
        function exponential(x)
            return exp((2.0 - x[1])^2) + exp((3.0 - x[2])^2)
        end

        function exponential_gradient!(storage, x)
            storage[1] = -2.0 * (2.0 - x[1]) * exp((2.0 - x[1])^2)
            storage[2] = -2.0 * (3.0 - x[2]) * exp((3.0 - x[2])^2)
            storage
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
        optimize(od, lb, ub, initial_x, Fminbox())
        nd = NonDifferentiable(exponential, initial_x)
        optimize(nd, lb, ub, initial_x, Fminbox(NelderMead()))
        od_forward = OnceDifferentiable(exponential, initial_x; autodiff = AutoForwardDiff())
        optimize(od_forward, lb, ub, initial_x, Fminbox())
        optimize(exponential, lb, ub, initial_x, Fminbox())
        optimize(exponential, exponential_gradient!, lb, ub, initial_x, Fminbox())
        optimize(od, lb, ub, initial_x)
        optimize(od_forward, lb, ub, initial_x)
        optimize(exponential, lb, ub, initial_x)
        optimize(exponential, exponential_gradient!, lb, ub, initial_x)
        @testset "inplace and autodiff keywords #616" begin
            optimize(exponential, lb, ub, initial_x, Fminbox())
            optimize(exponential, lb, ub, initial_x, Fminbox(); autodiff = AutoFiniteDiff(; fdtype = Val(:central)))
            optimize(exponential, lb, ub, initial_x, Fminbox(); autodiff = AutoForwardDiff())
            optimize(
                exponential,
                exponential_gradient,
                lb,
                ub,
                initial_x,
                Fminbox(),
                inplace = false,
            )
        end
        @testset "error for second order methods #616" begin
            @test_throws ArgumentError optimize(
                x -> x,
                (G, x) -> x,
                rand(1),
                rand(1),
                rand(1),
                Fminbox(Newton()),
            )
            @test_throws ArgumentError optimize(
                x -> x,
                (G, x) -> x,
                rand(1),
                rand(1),
                rand(1),
                Fminbox(NewtonTrustRegion()),
            )
        end
        @testset "allow for an Optim.Options to be passed #623" begin
            optimize(exponential, lb, ub, initial_x, Fminbox(), Optim.Options())
            optimize(
                exponential,
                exponential_gradient!,
                lb,
                ub,
                initial_x,
                Fminbox(),
                Optim.Options(),
            )
            @test_broken optimize(
                exponential,
                exponential_gradient,
                lb,
                ub,
                initial_x,
                Optim.Options(),
            )
        end
        @testset "Guard against gbarrier_norm == 0 in computation of initial mu #1233" begin
            l_inf, u_inf = fill(-Inf, 2), fill(Inf, 2)
        
            # gnorm > 0, gbarrier_norm == 0: previously mu = gnorm/0 = Inf
            res = optimize(exponential, l_inf, u_inf, initial_x, Fminbox(), Optim.Options())
            @test Optim.converged(res)
            @test Optim.minimizer(res) ≈ [2.0, 3.0] atol = 1e-3
                                
            # gnorm == 0 and gbarrier_norm == 0: previously mu = 0/0 = NaN
            # ([2.0, 3.0] is the stationary point of `exponential`)
            res = optimize(exponential, l_inf, u_inf, [2.0, 3.0], Fminbox(), Optim.Options())
            @test Optim.converged(res)
            @test Optim.minimizer(res) ≈ [2.0, 3.0]
        
            # initial_mu unit tests
            box_inf = Optim.BoxBarrier(l_inf, u_inf)
            @test Optim.initial_mu(box_inf, [0.0, 0.0], [1.0, 1.0], Fminbox()) == 0  # Inf case
            @test Optim.initial_mu(box_inf, [0.0, 0.0], [0.0, 0.0], Fminbox()) == 0  # NaN case
        
            # half-bounded box: a single finite bound must still give mu > 0
            box_half = Optim.BoxBarrier([-Inf, 0.0], [Inf, Inf])
            @test Optim.initial_mu(box_half, [0.0, 1.0], [1.0, 1.0], Fminbox()) > 0
        
            # explicitly non-finite user-supplied mu0 should still throw
            @test_throws ArgumentError Optim.initial_mu(box_inf, [0.0, 0.0], [1.0, 1.0],
                                                        Fminbox(LBFGS(); mu0 = Inf))
        end
    end
end

@testset "Fminbox boundary starts ($T)" for T in (Float32, Float64)
    options = Optim.Options(g_abstol = T(1e-5), outer_g_abstol = T(1e-5))
    method = Fminbox(GradientDescent(); mu0 = T(NaN), mufactor = T(0.001))
    cases = (
        (0, Inf, 0, 1, 0.01, -1),
        (-Inf, 0, 0, -1, -0.01, 1),
        (10, Inf, 10, 11, 10.1, 9),
        (-Inf, -10, -10, -11, -10.1, -9),
        (2, 6, 2, 4, 2.04, 1),
        (2, 6, 6, 4, 5.96, 7),
    )
    @testset "[$lower, $upper] from $start" for (lower, upper, start, target, interior, outside) in cases
        objective_points = T[]
        gradient_points = T[]
        f = x -> begin
            push!(objective_points, only(x))
            value = abs2(only(x) - T(target))
            @test isfinite(only(x)) && isfinite(value)
            return value
        end
        g! = (g, x) -> begin
            push!(gradient_points, only(x))
            g[1] = 2 * (only(x) - T(target))
            @test isfinite(only(x)) && isfinite(g[1])
            return g
        end

        result = @test_logs (:warn, r"Moving elements to the interior") optimize(
            f, g!, T[lower], T[upper], T[start], method, options,
        )
        @test first(objective_points) ≈ T(interior) rtol = 2 * eps(T)
        @test first(gradient_points) ≈ T(interior) rtol = 2 * eps(T)
        @test only(Optim.minimizer(result)) ≈ T(target) atol = T(1e-4) rtol = 0

        empty!(objective_points)
        empty!(gradient_points)
        @test_throws ArgumentError optimize(f, g!, T[lower], T[upper], T[outside], method, options)
        @test isempty(objective_points) && isempty(gradient_points)
    end

    largest = floatmax(T)
    @test Optim._fminbox_step_above(prevfloat(largest)) == largest
    @test_throws ArgumentError Optim._fminbox_step_above(largest)
end

@testset "#631" begin
    # Fminbox evaluates outside the box #861
    # https://github.com/JuliaNLSolvers/Optim.jl/issues/861
    for m in (GradientDescent(), ConjugateGradient(), BFGS(), LBFGS())
        optimize(
            x -> sqrt(x[1]),
            (g, x) -> (g[1] = 1 / (2 * sqrt(x[1]))),
            [0.0],
            [10.0],
            [1.0],
            Fminbox(m),
        )
        optimize(x -> sqrt(x[1]), [0.0], [10.0], [1.0], Fminbox(m); autodiff = AutoForwardDiff())
    end
end

@testset "#865" begin
    optimize(x -> sum(x), [0.0, 0.0], [2.0, 2.0], [1.0, 1.0], Fminbox(NelderMead()))
end

@testset "Finite equal Fminbox bounds" begin
    lower = [2.0, 0.0]
    @testset "$case" for (case, upper, x0, xstar, fstar) in (
            ("one free coordinate", [2.0, 1.0], [2.0, 5.0e-8], [2.0, 0.25], 0.0),
            ("all coordinates fixed", lower, copy(lower), lower, 0.03125),
        )
        function f(x)
            @assert all(lower .<= x .<= upper)
            return 2 * (x[1] - 2) + abs2(x[2] - 0.25) / 2
        end
        function g!(G, x)
            @assert all(lower .<= x .<= upper)
            G[1] = 2
            G[2] = x[2] - 0.25
            return G
        end
        function check_result(result)
            @test Optim.converged(result)
            xmin = Optim.minimizer(result)
            @test all(xmin[i] == lower[i] for i in eachindex(lower) if lower[i] == upper[i])
            @test xmin ≈ xstar atol = 1.0e-6
            @test Optim.minimum(result) ≈ fstar atol = 1.0e-12
        end

        @testset "$(summary(method))" for method in (LBFGS(), BFGS(), ConjugateGradient(), GradientDescent())
            box = Fminbox(method)
            @testset "Analytic gradient" begin
                check_result(optimize(f, g!, lower, upper, x0, box))
            end
            @testset "Default central differences" begin
                check_result(optimize(f, lower, upper, x0, box))
            end
            @testset "Forward differences" begin
                ad = Optim.ADTypes.AutoFiniteDiff(; fdtype = Val(:forward))
                check_result(optimize(f, lower, upper, x0, box; autodiff = ad))
            end
        end
    end

    function scalar_objective(x)
        @assert only(x) == 2.0
        return only(x) - 2.0
    end
    result = optimize(scalar_objective, 2.0, 2.0, [2.0])
    @test Optim.converged(result)
    @test Optim.minimizer(result) == [2.0]
    @test Optim.minimum(result) == 0.0

    upper = [2.0, 1.0]
    x0 = [2.0, 0.5]
    never_called(x) = error("Invalid input must be rejected before evaluating the objective.")
    @test_throws ArgumentError optimize(never_called, lower, upper, [2.1, 0.5])
    @test_throws ArgumentError optimize(never_called, lower, upper, x0, Fminbox(NelderMead()))
    @test_throws ArgumentError optimize(never_called, lower, upper, x0, Fminbox(BFGS(; manifold = Optim.Sphere())))
    ad = Optim.ADTypes.AutoFiniteDiff(; fdtype = Val(:complex))
    @test_throws ArgumentError optimize(never_called, lower, upper, x0; autodiff = ad)
end

struct FminboxFailingSearch end

function (::FminboxFailingSearch)(args...)
    throw(LineSearches.LineSearchException("forced failure", 0.0))
end

@testset "Fminbox final line search failure" begin
    method = Fminbox(LBFGS(; linesearch = FminboxFailingSearch()); mu0 = 0.25)
    function linear_gradient!(G, x)
        G .= (1, 0)
        return nothing
    end
    for (offset, inert) in ((0.0, 0.0), (1.0e20, 0.0), (0.0, 1.0e9), (0.0f0, 0.0f0))
        T = typeof(inert)
        l, u, x0 = T[0, inert - 1], T[1, inert + 1], T[0.25, inert]
        f(x) = offset + x[1]
        options = Optim.Options(; g_abstol = 0.3, outer_x_reltol = 0.01, outer_f_reltol = 0.01)
        result = optimize(f, linear_gradient!, l, u, x0, method, options)
        @test Optim.minimizer(result) == x0
        @test Optim.g_residual(result) == 0.25
        @test Optim.g_abstol(result) === T(options.outer_g_abstol)
        @test !Optim.x_converged(result) && !Optim.f_converged(result) && !Optim.g_converged(result)
        @test Optim.termination_code(result) == Optim.TerminationCode.FailedLinesearch
        @test !Optim.converged(result)

        result = optimize(f, linear_gradient!, l, u, x0, method, Optim.Options(; outer_g_abstol = 0.3))
        @test Optim.termination_code(result) == Optim.TerminationCode.GradientNorm
        @test Optim.g_converged(result) && Optim.converged(result)
        @test Optim.g_abstol(result) === T(0.3)
    end

    # Subtracting the step from x would round it away.
    offset = 1.0e16
    result = optimize(
        x -> x[1] - offset, linear_gradient!, [offset - 4, -1.0], [offset + 4, 1.0],
        [offset, 0.0], method,
    )
    @test Optim.g_residual(result) == 1.0
    @test Optim.termination_code(result) == Optim.TerminationCode.FailedLinesearch
    @test !Optim.converged(result)

    l, u = [-2.0], [2.0]
    x0 = [0.125]
    f_stationary(x) = 1 + abs2(x[1] - x0[1])
    g_stationary!(G, x) = (G[1] = 2 * (x[1] - x0[1]))
    result = optimize(f_stationary, g_stationary!, l, u, x0, method)
    @test iszero(Optim.g_residual(result))
    @test Optim.termination_code(result) == Optim.TerminationCode.GradientNorm
    @test Optim.g_converged(result) && Optim.converged(result)

    x_near_upper = [prevfloat(2.0)]
    f_blocked(x) = -x[1]
    g_blocked!(G, x) = (G[1] = -1.0)
    result = optimize(f_blocked, g_blocked!, l, u, x_near_upper, method)
    @test Optim.minimizer(result) == x_near_upper
    @test Optim.g_residual(result) == u[1] - x_near_upper[1]
    @test Optim.termination_code(result) == Optim.TerminationCode.GradientNorm
    @test Optim.g_converged(result) && Optim.converged(result)
end

@testset "Fminbox reports outer convergence tolerances" begin
    f(x) = abs2(x[1])
    g!(G, x) = (G[1] = 2 * x[1])
    method = Fminbox(
        BFGS(;
            linesearch = LineSearches.Static(),
            alphaguess = LineSearches.InitialStatic(; alpha = 0.125)
        ); mu0 = 0.0
    )
    for (outer, reason) in (
            ((; outer_g_abstol = 2.0), Optim.TerminationCode.GradientNorm),
            ((; outer_x_abstol = 0.3), Optim.TerminationCode.SmallXChange),
            ((; outer_f_abstol = 0.5), Optim.TerminationCode.SmallObjectiveChange),
            ((;), Optim.TerminationCode.Iterations),
        )
        options = Optim.Options(;
            iterations = 1, outer_iterations = 1,
            g_abstol = 0.4, x_abstol = 0.7, x_reltol = 0.6,
            f_abstol = 0.8, f_reltol = 0.9, outer...,
        )
        result = optimize(f, g!, [-2.0], [2.0], [1.0], method, options)
        @test Optim.minimizer(result) == [0.75]
        @test Optim.g_residual(result) == 1.5
        @test Optim.x_abstol(result) == options.outer_x_abstol
        @test Optim.x_reltol(result) == options.outer_x_reltol
        @test Optim.f_abstol(result) == options.outer_f_abstol
        @test Optim.f_reltol(result) == options.outer_f_reltol
        @test Optim.g_abstol(result) == options.outer_g_abstol
        @test Optim.x_converged(result) == (reason == Optim.TerminationCode.SmallXChange)
        @test Optim.f_converged(result) == (reason == Optim.TerminationCode.SmallObjectiveChange)
        @test Optim.g_converged(result) == (reason == Optim.TerminationCode.GradientNorm)
        @test Optim.converged(result) == (reason != Optim.TerminationCode.Iterations)
        @test Optim.termination_code(result) == reason
    end
end

@testset "Fminbox continues from a stationary barrier subproblem" begin
    f(x) = only(x)
    g!(G, x) = (G[1] = 1.0)
    x0 = [0.25]
    # f'(1/4) = 1 and b'(1/4) = -8/3. The first barrier subproblem
    # is stationary at the start, while the box minimum is at x = 0.
    result = optimize(
        f, g!, [0.0], [1.0], x0, Fminbox(LBFGS(); mu0 = 3/8),
        Optim.Options(; outer_iterations = 10),
    )
    @test Optim.iterations(result) > 1
    @test Optim.termination_code(result) == Optim.TerminationCode.GradientNorm
    @test Optim.g_residual(result) <= Optim.g_abstol(result)
    @test 0 <= only(Optim.minimizer(result)) <= Optim.g_abstol(result)
    limited = optimize(
        f, g!, [0.0], [1.0], x0, Fminbox(LBFGS(); mu0 = 3/8),
        Optim.Options(; outer_iterations = 1),
    )
    @test !Optim.converged(limited)
    @test Optim.termination_code(limited) == Optim.TerminationCode.Iterations
end


struct FminboxFailFirstSearch{L}
    search::L
    calls::Base.RefValue{Int}
end

function (ls::FminboxFailFirstSearch)(args...)
    ls.calls[] += 1
    ls.calls[] <= 2 && throw(LineSearches.LineSearchException("first barrier search failed", 0.0))
    return ls.search(args...)
end

@testset "Fminbox retries a failed search after lowering the barrier" begin
    f(x) = abs2(only(x))
    g!(G, x) = (G[1] = 2 * x[1])
    search = FminboxFailFirstSearch(LineSearches.HagerZhang(), Ref(0))
    method = Fminbox(LBFGS(; linesearch = search); mu0 = 0.25)
    result = optimize(f, g!, [-2.0], [2.0], [1.0], method)
    @test search.calls[] > 1
    @test Optim.converged(result)
    @test Optim.termination_code(result) == Optim.TerminationCode.GradientNorm
    @test Optim.minimizer(result) ≈ [0.0] atol = 1e-8
end
