from __future__ import annotations

import warnings

import pytest

try:
    import amplify
except ModuleNotFoundError:  # optional dependency for legacy surface
    amplify = None


@pytest.mark.skipif(
    amplify is None or not hasattr(amplify, "AmplifyClient"),
    reason="Amplify client bindings unavailable; legacy module import would fail",
)
def test_legacy_import_emits_deprecation_warning():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", category=DeprecationWarning)
        import selex_rbm.legacy.run_qubo  # noqa: F401

    assert any(issubclass(w.category, DeprecationWarning) for w in caught)
    assert any("0.3" in str(w.message) for w in caught)
