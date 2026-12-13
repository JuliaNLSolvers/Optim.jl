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
                return _objective
            end
        end
        nothing
    end
    _objective = find_outbox(N, boxl)
    # fminbox
    l = fill(-boxl, N)
    u = fill(boxl, N)
    initial_x = (rand(N) .- 0.5) .* boxl
    for _optimizer in (ConjugateGradient(), GradientDescent(), LBFGS(), BFGS())
        debug_printing && printstyled("Solver: ", summary(_optimizer), "\n", color = :green)
        results = optimize(_objective, l, u, initial_x, Fminbox(_optimizer))
        @test Optim.converged(results)
        test_summary(results, "Fminbox with $(summary(_optimizer))")
        opt_x = Optim.minimizer(results)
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


    @testset "objective call budget across barrier problems (#1099)" begin
        function solve_box(inner; limit = 0, passes = 5, stop_after = 0, start = 1.0, tolerances...)
            calls = Ref(0)
            function f(x)
                calls[] += 1
                return only(x)^2 / 2
            end
            g!(g, x) = copyto!(g, x)
            x0 = [start]
            obj = OnceDifferentiable(f, g!, x0)
            NLSolversBase.value!(obj, x0)
            calls[] = 0
            checkpoints = Int[]
            callback = _ -> begin
                push!(checkpoints, calls[])
                return length(checkpoints) == stop_after
            end
            options = Optim.Options(;
                f_calls_limit = limit, outer_iterations = passes, iterations = 2,
                callback, tolerances...,
            )
            method = Fminbox(inner; mu0 = 1.0, mufactor = 0.5)
            result = optimize(obj, [-2.0], [2.0], x0, method, options)
            @test Optim.f_calls(result) == calls[]
            @test NLSolversBase.f_calls(obj) == 1 + calls[]
            @test Optim.x_abstol(result) == options.outer_x_abstol
            @test Optim.x_reltol(result) == options.outer_x_reltol
            @test Optim.f_abstol(result) == options.outer_f_abstol
            @test Optim.f_reltol(result) == options.outer_f_reltol
            @test Optim.g_abstol(result) == options.outer_g_abstol
            return result, checkpoints
        end

        descent = GradientDescent(;
            alphaguess = LineSearches.InitialStatic(alpha = 0.5), linesearch = LineSearches.Static(),
        )
        simplex = NelderMead(;
            initial_simplex = Optim.AffineSimplexer(; a = 1 / 16, b = 0.0),
            parameters = Optim.FixedParameters(),
        )
        initial_callback, initial_checks = solve_box(simplex; stop_after = 1)
        @test only(initial_checks) > 0
        initial_tie, _ = solve_box(simplex; limit = only(initial_checks), stop_after = 1)
        for result in (initial_callback, initial_tie)
            @test Optim.termination_code(result) == Optim.TerminationCode.Callback
            @test !Optim.x_converged(result)
            @test !Optim.f_converged(result)
            @test !Optim.converged(result)
        end
        stationary, _ = solve_box(simplex; limit = only(initial_checks), stop_after = 1, start = 0.0)
        @test Optim.termination_code(stationary) == Optim.TerminationCode.GradientNorm
        @test Optim.g_converged(stationary) && Optim.converged(stationary)
        for limit in (0, typemax(Int))
            result, _ = solve_box(descent; limit, passes = 1, stop_after = 2)
            @test !Optim.iteration_limit_reached(result)
            @test Optim.termination_code(result) == Optim.TerminationCode.Callback
        end
        # Stop at the same first step and vary which tolerance the outer problem meets.
        _, first_step = solve_box(descent; stop_after = 2)
        first_step_budget = last(first_step)
        @test length(first_step) == 2
        @test first_step_budget > 0
        for (tolerances, expected) in (
            ((g_abstol = 1.0,), Optim.TerminationCode.ObjectiveCalls),
            ((outer_g_abstol = 1.0,), Optim.TerminationCode.GradientNorm),
            ((outer_x_abstol = 0.5,), Optim.TerminationCode.SmallXChange),
            ((outer_x_reltol = 1.0,), Optim.TerminationCode.SmallXChange),
            ((outer_f_abstol = 0.5,), Optim.TerminationCode.SmallObjectiveChange),
            ((outer_f_reltol = 2.0,), Optim.TerminationCode.SmallObjectiveChange),
        )
            result, checkpoints = solve_box(descent; limit = first_step_budget, tolerances...)
            @test checkpoints == first_step
            @test Optim.f_calls(result) == first_step_budget
            @test Optim.iterations(result) == 1
            @test Optim.termination_code(result) == expected
            @test Optim.converged(result) == (expected != Optim.TerminationCode.ObjectiveCalls)
        end
        callback_tie, _ = solve_box(descent; limit = first_step_budget, stop_after = 2)
        @test Optim.termination_code(callback_tie) == Optim.TerminationCode.Callback

        for inner in (descent, simplex)
            first_pass, first_checks = solve_box(inner; passes = 1)
            two_passes, checks = solve_box(inner; passes = 2)
            @test Optim.iterations(two_passes) == 2
            # Each inner solve calls back at initialization, then after each completed step.
            step = length(first_checks) + 2
            @test 0 < Optim.f_calls(first_pass) < checks[step] < last(checks)
            tied, _ = solve_box(inner; limit = checks[step], passes = 2)
            @test Optim.iteration_limit_reached(tied)
            @test Optim.termination_code(tied) == Optim.TerminationCode.Iterations
            for (limit, passes, expected) in (
                (Optim.f_calls(first_pass), 1, first_checks),
                (checks[step], 2, checks[1:step]),
                (checks[step] + 1, 2, checks),
            )
                result, actual = solve_box(inner; limit)
                @test actual == expected
                @test Optim.iterations(result) == passes
                @test Optim.termination_code(result) == Optim.TerminationCode.ObjectiveCalls
                @test !Optim.converged(result)
            end
        end

        @testset "budget reached after the final inner callback" begin
            calls = Ref(0)
            function counted(x)
                calls[] += 1
                return only(x)^2 / 2
            end
            slope!(g, x) = copyto!(g, x)
            lower, upper, x0 = [-2.0], [2.0], [1.0]
            box = Fminbox(simplex; mu0 = 1.0)
            checkpoints = Int[]
            callback = _ -> begin
                push!(checkpoints, calls[])
                return false
            end
            first = optimize(counted, slope!, lower, upper, x0, box,
                Optim.Options(iterations = 1, outer_iterations = 1, callback = callback))
            # Nelder-Mead evaluates its final centroid, then Fminbox evaluates the bare objective.
            budget = calls[]
            @test last(checkpoints) < budget
            @test Optim.f_calls(first) == budget

            calls[] = 0
            result = optimize(counted, lower, upper, x0, box, Optim.Options(iterations = 1, f_calls_limit = budget))
            @test Optim.f_calls(result) == budget
            @test calls[] > budget # finite differences also evaluate the function for the gradient
            @test Optim.iterations(result) == 1
            @test Optim.minimizer(result) == Optim.minimizer(first)
            @test Optim.termination_code(result) == Optim.TerminationCode.ObjectiveCalls
            @test !Optim.converged(result)
        end
    end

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
