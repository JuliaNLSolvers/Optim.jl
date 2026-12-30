module TestOptim

using Test
import Optim
import MathOptInterface as MOI

function runtests()
    for name in names(@__MODULE__; all = true)
        if startswith("$(name)", "test_")
            @testset "$(name)" begin
                getfield(@__MODULE__, name)()
            end
        end
    end
    return
end

function test_SolverName()
    @test MOI.get(Optim.Optimizer(), MOI.SolverName()) == "Optim"
end

function test_supports_incremental_interface()
    @test MOI.supports_incremental_interface(Optim.Optimizer())
end

function test_nonlinear_primal_feasibility()
    model = Optim.Optimizer()
    for (rhs, start, tol, feasible) in (
        (-1.0, 0.25, 1e-8, false),
        (1.0, 0.25, 1e-8, true),
        (-1e-7, 0.001, 1e-6, true),
        (-1e-7, 0.001, 1e-8, false),
    )
        MOI.empty!(model)
        @test MOI.get(model, MOI.PrimalStatus()) == MOI.NO_SOLUTION
        MOI.set(model, MOI.RawOptimizerAttribute("g_abstol"), tol)
        x = MOI.add_variable(model)
        MOI.set(model, MOI.VariablePrimalStart(), x, start)
        f = MOI.ScalarNonlinearFunction(:^, Any[x, 2])
        MOI.set(model, MOI.ObjectiveSense(), MOI.MIN_SENSE)
        MOI.set(model, MOI.ObjectiveFunction{typeof(f)}(), f)
        MOI.add_constraint(model, f, MOI.EqualTo(rhs))
        MOI.optimize!(model)
        residual = abs(MOI.get(model, MOI.VariablePrimal(), x)^2 - rhs)
        @test (residual <= tol) == feasible
        if feasible
            @test MOI.get(model, MOI.TerminationStatus()) == MOI.LOCALLY_SOLVED
            @test MOI.get(model, MOI.PrimalStatus()) == MOI.FEASIBLE_POINT
        else
            @test MOI.get(model, MOI.TerminationStatus()) == MOI.LOCALLY_INFEASIBLE
            @test MOI.get(model, MOI.PrimalStatus()) == MOI.INFEASIBLE_POINT
        end
        @test MOI.get(model, MOI.PrimalStatus(2)) == MOI.NO_SOLUTION
    end
    return
end

function test_primal_feasibility_after_failed_line_search()
    model = Optim.Optimizer()
    tol = 1e-6
    rhs = -1e-7
    curvature = 1e16
    MOI.set(model, MOI.RawOptimizerAttribute("g_abstol"), tol)
    x, y = MOI.add_variables(model, 2)
    MOI.set(model, MOI.VariablePrimalStart(), x, 0.001)
    MOI.set(model, MOI.VariablePrimalStart(), y, 1.0)
    c = MOI.ScalarNonlinearFunction(:^, Any[x, 2])
    dy = MOI.ScalarNonlinearFunction(:-, Any[y, 1.0])
    dy2 = MOI.ScalarNonlinearFunction(:^, Any[dy, 2])
    quadratic = MOI.ScalarNonlinearFunction(:*, Any[curvature, dy2])
    f = MOI.ScalarNonlinearFunction(:+, Any[c, dy, quadratic])
    MOI.set(model, MOI.ObjectiveSense(), MOI.MIN_SENSE)
    MOI.set(model, MOI.ObjectiveFunction{typeof(f)}(), f)
    MOI.add_constraint(model, c, MOI.EqualTo(rhs))
    MOI.optimize!(model)
    x_value = MOI.get(model, MOI.VariablePrimal(), x)
    y_value = MOI.get(model, MOI.VariablePrimal(), y)
    @test abs(x_value^2 - rhs) <= tol
    # The constraint is independent of y, so this is a Lagrangian derivative.
    @test abs(1 + 2 * curvature * (y_value - 1)) > tol
    @test MOI.get(model, MOI.PrimalStatus()) == MOI.FEASIBLE_POINT
    @test MOI.get(model, MOI.TerminationStatus()) == MOI.SLOW_PROGRESS
    @test MOI.get(model, MOI.RawStatusString()) == "FailedLinesearch"
    return
end

function test_MOI_Test()
    model = MOI.instantiate(Optim.Optimizer; with_cache_type = Float64)
    MOI.set(model, MOI.Silent(), true)
    MOI.Test.runtests(
        model,
        MOI.Test.Config(
            atol = 1e-6,
            rtol = 1e-6,
            optimal_status = MOI.LOCALLY_SOLVED,
            exclude = Any[
                MOI.ConstraintBasisStatus,
                MOI.VariableBasisStatus,
                MOI.ObjectiveBound,
                MOI.DualObjectiveValue,
                MOI.SolverVersion,
                MOI.ConstraintDual,
            ],
        ),
        exclude = [
            # FIXME Incorrect solution
            r"test_nonlinear_with_scalar_quadratic_function_with_off_diag$",
            r"test_nonlinear_expression_hs071$",
            r"test_nonlinear_expression_hs071_epigraph$",
            # Detecting infeasibility not supported
            r"test_solve_TerminationStatus_DUAL_INFEASIBLE$",
        ],
    )
    return
end

end # module TestOptim

TestOptim.runtests()
