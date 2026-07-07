import sys
import types

import numpy as np
import pytest
import torch
from typing import Any, Dict

import selex_rbm.qubo.solvers as solvers
from selex_rbm.qubo.builder import QuboProblem, RbmParameters
from selex_rbm.qubo.config import SolverConfig

# The Amplify SDK is an optional dependency (`.[qubo]`); skip these backend
# tests when it is not installed so the base CI (`.[ci]`) stays green.
pytest.importorskip("amplify")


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
        self.duplicate = None


class StubFixstarsClient(_BaseStubClient):
    instances = []

    def __init__(self):
        super().__init__()
        self.parameters = types.SimpleNamespace(timeout=None, num_gpus=None, outputs=StubOutputs())


class StubAmplifyAEClient(_BaseStubClient):
    instances = []

    def __init__(self):
        super().__init__()
        self.parameters = types.SimpleNamespace(
            time_limit_ms=None,
            num_gpus=None,
            duplicate_solutions=None,
        )
        self.solver = None


class StubFujitsuClient(_BaseStubClient):
    instances = []

    def __init__(self):
        super().__init__()
        self.parameters = types.SimpleNamespace(
            time_limit_sec=None,
            num_output_solution=None,
            num_run=None,
        )
        self.set_one_way_one_hot_groups = None


def test_decode_amplify_solutions_filters_constraint_violations(stub_problem):
    from amplify import VariableGenerator

    params = stub_problem.rbm
    D, Q, H = params.weights.shape
    gen = VariableGenerator()
    v_var = gen.array("Binary", shape=(D, Q))
    h_var = gen.array("Binary", shape=(H,))

    def vid(i: int, k: int) -> int:
        return int(v_var[i, k].id)

    def hid(j: int) -> int:
        return int(h_var[j].id)

    invalid_non_one_hot = {
        vid(0, 0): 1.0,
        vid(0, 1): 1.0,
        vid(1, 2): 1.0,
        hid(0): 0.0,
    }
    valid_2 = {
        vid(0, 3): 1.0,
        vid(1, 1): 1.0,
        hid(0): 1.0,
    }
    valid = {
        vid(0, 0): 1.0,
        vid(1, 2): 1.0,
        hid(0): 0.0,
    }
    result = types.SimpleNamespace(
        solutions=[
            types.SimpleNamespace(values=invalid_non_one_hot),
            types.SimpleNamespace(values=valid_2),
            types.SimpleNamespace(values=valid),
        ]
    )

    decoded = solvers._decode_amplify_solutions(
        params,
        v_var,
        h_var,
        result,
        top_k=10,
        max_hiddens=0,
    )
    assert [item.sequence for item in decoded] == ["UC", "AG"]


@pytest.mark.usefixtures("stub_amplify")
def test_fixstars_solver_applies_configuration(monkeypatch, stub_problem, stub_amplify):
    StubFixstarsClient.instances.clear()
    monkeypatch.delattr("amplify.AmplifyAEClient", raising=False)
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
    assert client.parameters.outputs.duplicate is True
    assert client.parameters.outputs.num_outputs == 5


@pytest.mark.usefixtures("stub_amplify")
@pytest.mark.parametrize("solver_mode", ["PUBO", "CONSTRAINT"])
def test_fixstars_solver_sets_amplify_ae_solver_mode(
    monkeypatch, stub_problem, stub_amplify, solver_mode
):
    StubAmplifyAEClient.instances.clear()
    monkeypatch.setattr("amplify.AmplifyAEClient", StubAmplifyAEClient, raising=False)

    def _unexpected_fixstars_client():
        raise AssertionError("FixstarsClient path should not be used in this test")

    monkeypatch.setattr("amplify.FixstarsClient", _unexpected_fixstars_client)

    cfg = SolverConfig(
        mode="fixstars",
        token="TOKEN",
        fixstars_solver=solver_mode,
        fixstars_num_outputs=2,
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

    assert len(result) == 1
    assert StubAmplifyAEClient.instances, "AmplifyAEClient should be instantiated"
    client = StubAmplifyAEClient.instances[-1]
    assert client.solver == solver_mode
    assert client.parameters.time_limit_ms == 1500
    assert client.parameters.duplicate_solutions is True


@pytest.mark.usefixtures("stub_amplify")
def test_fixstars_solver_rejects_unknown_solver_mode(monkeypatch, stub_problem, stub_amplify):
    StubFixstarsClient.instances.clear()
    monkeypatch.setattr("amplify.FixstarsClient", StubFixstarsClient)
    cfg = SolverConfig(mode="fixstars", token="TOKEN", fixstars_solver="INVALID")
    solver = solvers.get_solver("fixstars", cfg)
    with pytest.raises(ValueError, match="Unsupported Fixstars solver mode"):
        solver.solve(
            stub_problem,
            top_k=3,
            num_solves=10,
            timeout_ms=1500,
            token="TOKEN",
            seed=42,
            simulation_samples=0,
        )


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
    assert client.parameters.num_output_solution == 3
    assert client.parameters.num_run == 10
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
        instances = []

        def __init__(self):
            self.__class__.instances.append(self)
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
                {"config": "010100001"},  # invalid one-hot pattern; should be filtered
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
    assert len(results) == 1
    assert results[0].sequence == "AG"
    assert FakeDA.instances, "Pyfjsvda should be instantiated"
    solver_kwargs = FakeDA.instances[-1].solver_kwargs
    assert solver_kwargs is not None
    assert solver_kwargs["time_limit_sec"] == 2
    assert solver_kwargs["num_output_solution"] == 2
    assert solver_kwargs["num_run"] == 3
    assert solver_kwargs["one_way_one_hot_groups"] == {"numbers": [4, 4]}


def test_fujitsu_local_solver_falls_back_to_min_feasible_when_filtered_empty(
    monkeypatch, stub_problem
):
    class FakePoly:
        def __init__(self, bit):
            self.bit = bit
            self.terms = []

        def add_term(self, coeff, i=None, j=None):
            self.terms.append((coeff, i, j))

    class FakeDA:
        instances = []

        def __init__(self):
            self.__class__.instances.append(self)
            self._list = []
            self._min = {"config": "100000101"}

        def create_poly(self, bit):
            return FakePoly(bit)

        def create_inequalities(self, bit):
            return types.SimpleNamespace(append_inequality=lambda *args, **kwargs: None)

        def solver(self, **kwargs):
            return None

        def minimize(self, bp, penalty_poly=None, inequalities=None, **kwargs):
            # Invalid one-hot solution only; decode should filter this out.
            self._list = [{"config": "010100001"}]

        def get_solution_list(self):
            return self._list

        def get_min_feasible_solution(self):
            return self._min

    fake_module = types.SimpleNamespace(Pyfjsvda=FakeDA)
    monkeypatch.setitem(sys.modules, "Pyfjsvda", fake_module)

    solver = solvers.get_solver("fujitsu-da-local", SolverConfig(mode="fujitsu-da-local"))
    results = solver.solve(
        stub_problem,
        top_k=2,
        num_solves=3,
        timeout_ms=1500,
        token=None,
        seed=123,
        simulation_samples=0,
    )

    assert len(results) == 1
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


def test_simulated_solver_batches_sampling_when_batch_size_set(monkeypatch, stub_problem):
    calls = []

    def _fake_sample(rbm, *, num_samples, burn_in, device):
        calls.append(int(num_samples))
        # Deterministic visible one-hot: always pick category 0 at each position.
        v = torch.zeros(int(num_samples), rbm.D, rbm.Q, device=torch.device("cpu"))
        v[:, :, 0] = 1.0
        return v

    monkeypatch.setattr(solvers, "sample_from_single_rbm", _fake_sample)

    cfg = SolverConfig(mode="simulated", simulation_device="cpu", simulation_batch_size=25)
    solver = solvers.get_solver("simulated", cfg)
    assert isinstance(solver, solvers.SimulatedSolver)

    out = solver.solve(
        stub_problem,
        top_k=1,
        num_solves=1,
        timeout_ms=1,
        token=None,
        seed=123,
        simulation_samples=0,
    )

    assert calls == [25, 25, 25, 25]
    assert len(out) == 1


def test_simulated_solver_unbatched_sampling_by_default(monkeypatch, stub_problem):
    calls = []

    def _fake_sample(rbm, *, num_samples, burn_in, device):
        calls.append(int(num_samples))
        v = torch.zeros(int(num_samples), rbm.D, rbm.Q, device=torch.device("cpu"))
        v[:, :, 0] = 1.0
        return v

    monkeypatch.setattr(solvers, "sample_from_single_rbm", _fake_sample)

    cfg = SolverConfig(mode="simulated", simulation_device="cpu")
    solver = solvers.get_solver("simulated", cfg)
    assert isinstance(solver, solvers.SimulatedSolver)

    out = solver.solve(
        stub_problem,
        top_k=1,
        num_solves=1,
        timeout_ms=1,
        token=None,
        seed=123,
        simulation_samples=0,
    )

    assert calls == [100]
    assert len(out) == 1


def test_simulated_solver_returns_top_k_unique_by_objective(monkeypatch):
    D = 3
    Q = 4
    H = 1
    weights = np.zeros((D, Q, H), dtype=np.float64)
    visible_bias = np.zeros((D, Q), dtype=np.float64)
    hidden_bias = np.zeros((H,), dtype=np.float64)

    # Unique objective per sequence via base-4 encoding (A=1, C=2, G=3, U=4) over positions.
    base_values = np.asarray([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    for pos, factor in enumerate([1.0, 10.0, 100.0]):
        visible_bias[pos, :] = base_values * factor

    params = RbmParameters(weights=weights, visible_bias=visible_bias, hidden_bias=hidden_bias)
    problem = QuboProblem(rbm=params, weight_constraint=0.1, max_hiddens=0)

    bases = ["A", "C", "G", "U"]
    unique = [a + b + c for a in bases for b in bases for c in bases]
    seqs = (unique * 2)[:100]

    mapping = {"A": 0, "C": 1, "G": 2, "U": 3}

    def _to_onehot(seq: str) -> torch.Tensor:
        t = torch.zeros(D, Q, dtype=torch.float32)
        for i, ch in enumerate(seq):
            t[i, mapping[ch]] = 1.0
        return t

    samples = torch.stack([_to_onehot(seq) for seq in seqs], dim=0)
    offset = 0

    def _fake_sample(rbm, *, num_samples, burn_in, device):
        nonlocal offset
        n = int(num_samples)
        chunk = samples[offset : offset + n].to(device)
        offset += n
        return chunk

    monkeypatch.setattr(solvers, "sample_from_single_rbm", _fake_sample)

    cfg = SolverConfig(mode="simulated", simulation_device="cpu", simulation_batch_size=25)
    solver = solvers.get_solver("simulated", cfg)

    out = solver.solve(
        problem,
        top_k=3,
        num_solves=1,
        timeout_ms=1,
        token=None,
        seed=123,
        simulation_samples=100,
    )

    assert [item.sequence for item in out] == ["UUU", "GUU", "CUU"]
