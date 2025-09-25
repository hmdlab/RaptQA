import types

import numpy as np
import pytest
import torch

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
def stub_decode_components():
    v_matrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=int)
    h_bits = np.array([1], dtype=int)

    class Decoder:
        def __init__(self, payload):
            self.payload = payload

        def decode(self, _):
            return self.payload

    v_var = Decoder(v_matrix)
    h_var = Decoder(h_bits)
    params = RbmParameters(
        weights=np.zeros((2, 4, 1), dtype=np.float64),
        visible_bias=np.zeros((2, 4), dtype=np.float64),
        hidden_bias=np.zeros((1,), dtype=np.float64),
    )
    return params, v_var, h_var


@pytest.fixture()
def stub_amplify(monkeypatch, stub_decode_components):
    params, v_var, h_var = stub_decode_components

    def fake_builder(problem):
        return params, object(), v_var, h_var

    monkeypatch.setattr(solvers, "_build_amplify_formulation", fake_builder)

    class FakeResult:
        def __init__(self):
            self.solutions = [types.SimpleNamespace(values={})]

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
