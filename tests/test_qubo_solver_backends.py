import sys
import types

import numpy as np
import pytest
import torch
from typing import Any, Dict

import selex_rbm.qubo.solvers as solvers
from selex_rbm.qubo.builder import QuboProblem, RbmParameters
from selex_rbm.qubo.config import SolverConfig


@pytest.fixture()
def stub_problem():
    weights = np.zeros((2, 4, 1), dtype=np.float64)
    visible_bias = np.zeros((2, 4), dtype=np.float64)
    hidden_bias = np.zeros((1,), dtype=np.float64)
    params = RbmParameters(weights=weights, visible_bias=visible_bias, hidden_bias=hidden_bias)
    return QuboProblem(rbm=params, weight_constraint=0.1, max_hiddens=0)


@pytest.fixture()
def stub_amplify(monkeypatch, stub_problem):
    from amplify import VariableGenerator

    params = stub_problem.rbm
    D, Q, H = params.weights.shape
    gen = VariableGenerator()
    v_var = gen.array("Binary", shape=(D, Q))
    h_var = gen.array("Binary", shape=(H,))

    def fake_builder(problem):
        assert problem is stub_problem
        return params, object(), v_var, h_var

    monkeypatch.setattr(solvers, "_build_amplify_formulation", fake_builder)

    value_map: Dict[Any, float] = {}
    for i in range(D):
        for k in range(Q):
            poly = v_var[i, k]
            value_map[poly] = 1.0 if k == 0 else 0.0
    for j in range(H):
        poly = h_var[j]
        value_map[poly] = 0.0

    configuration = {
        str(getattr(poly, "id")): bool(val)
        for poly, val in value_map.items()
        if hasattr(poly, "id")
    }

    class FakeResult:
        def __init__(self):
            self.solutions = [types.SimpleNamespace(values=value_map)]
            self.filter_solution = True
            self.num_solves = 1
            self.client_result = types.SimpleNamespace(
                qubo_solution=types.SimpleNamespace(
                    solutions=[types.SimpleNamespace(configuration=configuration)],
                    result_status=True,
                    progress=[],
                    timing={},
                ),
                status="Success",
                message="",
            )

    def fake_solve(objective, client, *, filter_solution, num_solves):
        return FakeResult()

    monkeypatch.setattr("amplify.solve", fake_solve)


class _BaseStubClient:
    instances = []

    def __init__(self):
        self.__class__.instances.append(self)
        self.token = None


class StubOutputs:
    def __init__(self):
        self.num_outputs = None


class StubFixstarsClient(_BaseStubClient):
    instances = []

    def __init__(self):
        super().__init__()
        self.parameters = types.SimpleNamespace(timeout=None, num_gpus=None, outputs=StubOutputs())


class StubFujitsuClient(_BaseStubClient):
    instances = []

    def __init__(self):
        super().__init__()
        self.parameters = types.SimpleNamespace(time_limit_sec=None)
        self.set_one_way_one_hot_groups = None


@pytest.mark.usefixtures("stub_amplify")
def test_fixstars_solver_applies_configuration(monkeypatch, stub_problem, stub_amplify):
    StubFixstarsClient.instances.clear()
    monkeypatch.setattr("amplify.FixstarsClient", StubFixstarsClient)

    cfg = SolverConfig(
        mode="fixstars",
        token="TOKEN",
        fixstars_num_gpus=2,
        fixstars_num_outputs=5,
    )
    solver = solvers.get_solver("fixstars", cfg)
    result = solver.solve(
        stub_problem,
        top_k=3,
        num_solves=10,
        timeout_ms=1500,
        token="TOKEN",
        seed=42,
        simulation_samples=0,
    )

    assert isinstance(solver, solvers.FixstarsSolver)
    assert len(result) == 1
    assert StubFixstarsClient.instances, "client should be instantiated"
    client = StubFixstarsClient.instances[-1]
    assert client.token == "TOKEN"
    assert client.parameters.timeout.total_seconds() == pytest.approx(1.5)
    assert client.parameters.num_gpus == 2
    assert client.parameters.outputs.num_outputs == 5


@pytest.mark.usefixtures("stub_amplify")
def test_fujitsu_solver_supports_time_limit(monkeypatch, stub_problem, stub_amplify):
    StubFujitsuClient.instances.clear()
    monkeypatch.setattr("amplify.FujitsuDA4Client", StubFujitsuClient)

    cfg = SolverConfig(
        mode="fujitsu",
        token="TOKEN",
        fujitsu_time_limit_sec=12.5,
        fujitsu_one_way_one_hot=True,
    )
    solver = solvers.get_solver("fujitsu", cfg)
    result = solver.solve(
        stub_problem,
        top_k=3,
        num_solves=10,
        timeout_ms=3000,
        token="TOKEN",
        seed=0,
        simulation_samples=0,
    )

    assert isinstance(solver, solvers.FujitsuDASolver)
    assert len(result) == 1
    assert StubFujitsuClient.instances, "client should be instantiated"
    client = StubFujitsuClient.instances[-1]
    assert client.token == "TOKEN"
    time_limit = client.parameters.time_limit_sec
    if hasattr(time_limit, "total_seconds"):
        assert time_limit.total_seconds() == pytest.approx(12.5)
    else:
        assert time_limit == pytest.approx(12.5)
    assert client.set_one_way_one_hot_groups is True


def test_fujitsu_solver_decodes_client_result(monkeypatch, stub_problem):
    from amplify import VariableGenerator

    StubFujitsuClient.instances.clear()
    monkeypatch.setattr("amplify.FujitsuDA4Client", StubFujitsuClient)

    params = stub_problem.rbm
    D, Q, H = params.weights.shape
    gen = VariableGenerator()
    v_var = gen.array("Binary", shape=(D, Q))
    h_var = gen.array("Binary", shape=(H,))

    def fake_builder(problem):
        assert problem is stub_problem
        return params, object(), v_var, h_var

    monkeypatch.setattr(solvers, "_build_amplify_formulation", fake_builder)

    configuration = {
        str(v_var[0, 0].id): True,
        str(v_var[1, 2].id): True,
        str(h_var[0].id): True,
    }

    class FakeFujitsuSolution:
        def __init__(self, config):
            self.configuration = config
            self.energy = 0.0
            self.penalty_energy = 0.0
            self.frequency = 1

    class FakeResult:
        def __init__(self, config):
            self.solutions = []
            self.filter_solution = True
            self.num_solves = 1
            self.client_result = types.SimpleNamespace(
                qubo_solution=types.SimpleNamespace(
                    solutions=[FakeFujitsuSolution(config)],
                    result_status=True,
                    progress=[],
                    timing={},
                ),
                status="Success",
                message="",
            )

    def fake_solve(objective, client, *, filter_solution, num_solves):
        assert filter_solution is True
        assert num_solves == 1
        return FakeResult(configuration)

    monkeypatch.setattr("amplify.solve", fake_solve)

    cfg = SolverConfig(mode="fujitsu", token="TOKEN")
    solver = solvers.get_solver("fujitsu", cfg)
    results = solver.solve(
        stub_problem,
        top_k=5,
        num_solves=1,
        timeout_ms=2000,
        token="TOKEN",
        seed=123,
        simulation_samples=0,
    )

    assert len(results) == 1
    solution = results[0]
    # Sequence length is 2 with alphabet order A,C,G,U; expect base indices 0 and 2 → "AG"
    assert solution.sequence == "AG"
    assert solution.h_bits.tolist() == [1]


def test_fujitsu_local_solver_uses_pyfjsvda(monkeypatch, stub_problem):
    class FakePoly:
        def __init__(self, bit):
            self.bit = bit
            self.terms = []

        def add_term(self, coeff, i=None, j=None):
            self.terms.append((coeff, i, j))

    class FakeInequalities:
        def __init__(self, bit):
            self.bit = bit
            self.constraints = []

        def append_inequality(self, coeffs, limit, penalty=1):
            self.constraints.append((coeffs, limit, penalty))

    class FakeDA:
        def __init__(self):
            self.solver_kwargs = None
            self.minimize_kwargs = None
            self._solutions = []

        def create_poly(self, bit):
            return FakePoly(bit)

        def create_inequalities(self, bit):
            return FakeInequalities(bit)

        def solver(self, **kwargs):
            self.solver_kwargs = kwargs

        def minimize(self, bp, penalty_poly=None, inequalities=None, **kwargs):
            self.minimize_kwargs = {
                "bp": bp,
                "penalty_poly": penalty_poly,
                "inequalities": inequalities,
                **kwargs,
            }
            self._solutions = [
                {"config": "100000101"},
            ]

        def get_solution_list(self):
            return self._solutions

        def get_min_feasible_solution(self):
            return self._solutions

    fake_module = types.SimpleNamespace(Pyfjsvda=FakeDA)
    monkeypatch.setitem(sys.modules, "Pyfjsvda", fake_module)

    cfg = SolverConfig(mode="fujitsu-da-local")
    solver = solvers.get_solver("fujitsu-da-local", cfg)
    results = solver.solve(
        stub_problem,
        top_k=2,
        num_solves=3,
        timeout_ms=1500,
        token=None,
        seed=123,
        simulation_samples=0,
    )

    assert isinstance(solver, solvers.FujitsuDALocalSolver)
    assert results, "expected at least one local DA solution"
    assert results[0].sequence == "AG"


def test_simulated_solver_default_auto_uses_cpu_without_gpu(monkeypatch):
    monkeypatch.setattr(solvers.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(solvers.torch.cuda, "device_count", lambda: 0)

    cfg = SolverConfig(mode="simulated")
    solver = solvers.get_solver("simulated", cfg)
    assert isinstance(solver, solvers.SimulatedSolver)
    assert str(solver.device) == "cpu"


def test_simulated_solver_device_auto_prefers_cuda(monkeypatch):
    monkeypatch.setattr(solvers.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(solvers.torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(solvers.torch.cuda, "get_device_name", lambda _: "Fake GPU")

    cfg = SolverConfig(mode="simulated")
    solver = solvers.get_solver("simulated", cfg)
    assert isinstance(solver.device, torch.device)
    assert solver.device.type == "cuda"
    assert solver.device.index == 0


def test_simulated_solver_auto_falls_back_when_device_check_fails(monkeypatch):
    monkeypatch.setattr(solvers.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(solvers.torch.cuda, "device_count", lambda: 1)

    def _raise(_):
        raise RuntimeError("boom")

    monkeypatch.setattr(solvers.torch.cuda, "get_device_name", _raise)

    cfg = SolverConfig(mode="simulated")
    solver = solvers.get_solver("simulated", cfg)
    assert isinstance(solver.device, torch.device)
    assert solver.device.type == "cpu"


def test_simulated_solver_respects_explicit_cpu():
    cfg = SolverConfig(mode="simulated", simulation_device="cpu")
    solver = solvers.get_solver("simulated", cfg)
    assert isinstance(solver, solvers.SimulatedSolver)
    assert str(solver.device) == "cpu"


def test_simulated_solver_invalid_device_raises():
    cfg = SolverConfig(mode="simulated", simulation_device="not-a-device")
    with pytest.raises(ValueError):
        solvers.get_solver("simulated", cfg)
