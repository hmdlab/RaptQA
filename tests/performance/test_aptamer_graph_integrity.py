import sys
import textwrap
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.performance.aptamer_graph_utils import (  # noqa: E402
    DEFAULT_EDGE_ATTRIBUTES,
    DEFAULT_NODE_ATTRIBUTES,
    GraphStats,
    validate_xgmml,
)


def _write_xgmml(tmp_path: Path, body: str) -> Path:
    content = textwrap.dedent(
        f"""\
        <?xml version="1.0"?>
        <graph xmlns="http://www.cs.rpi.edu/XGMML">
        {body}
        </graph>
        """
    ).strip()
    xgmml_path = tmp_path / "graph.xgmml"
    xgmml_path.write_text(content, encoding="utf-8")
    return xgmml_path


def test_validate_xgmml_success(tmp_path: Path) -> None:
    body = """
      <node id="seq_0" label="seq_0">
        <att type="string" name="sequence" value="ACGU" />
        <att type="string" name="structure" value="(((." />
      </node>
      <node id="seq_1" label="seq_1">
        <att type="string" name="sequence" value="UGCA" />
        <att type="string" name="structure" value="..((" />
      </node>
      <edge source="seq_0" target="seq_1" label="seq_0 to seq_1">
        <att type="integer" name="editDistance" value="4" />
        <att type="integer" name="treeDistance" value="2" />
      </edge>
    """
    path = _write_xgmml(tmp_path, body)

    stats = validate_xgmml(path)

    assert isinstance(stats, GraphStats)
    assert stats.node_count == 2
    assert stats.edge_count == 1
    assert DEFAULT_NODE_ATTRIBUTES.issubset(stats.node_attributes)
    assert DEFAULT_EDGE_ATTRIBUTES.issubset(stats.edge_attributes)


def test_validate_xgmml_missing_node_attribute(tmp_path: Path) -> None:
    body = """
      <node id="seq_0" label="seq_0">
        <att type="string" name="sequence" value="ACGU" />
      </node>
      <edge source="seq_0" target="seq_0" label="loop">
        <att type="integer" name="editDistance" value="0" />
        <att type="integer" name="treeDistance" value="0" />
      </edge>
    """
    path = _write_xgmml(tmp_path, body)

    with pytest.raises(ValueError) as excinfo:
        validate_xgmml(path)
    assert "structure" in str(excinfo.value)


def test_validate_xgmml_missing_edge_attribute(tmp_path: Path) -> None:
    body = """
      <node id="seq_0" label="seq_0">
        <att type="string" name="sequence" value="ACGU" />
        <att type="string" name="structure" value="(((." />
      </node>
      <node id="seq_1" label="seq_1">
        <att type="string" name="sequence" value="UGCA" />
        <att type="string" name="structure" value="..((" />
      </node>
      <edge source="seq_0" target="seq_1" label="seq_0 to seq_1">
        <att type="integer" name="editDistance" value="4" />
      </edge>
    """
    path = _write_xgmml(tmp_path, body)

    with pytest.raises(ValueError) as excinfo:
        validate_xgmml(path)
    assert "treeDistance" in str(excinfo.value)
