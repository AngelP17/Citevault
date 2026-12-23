import pytest

from citevault.documents import load_markdown_text
from citevault.graph import GraphExpander, GraphExpansionConfig, build_graph_manifest
from citevault.schema import Chunk, SearchHit


def test_manifest_retains_obsidian_type():
    doc = load_markdown_text("---\ntype: graph-cluster\n---\n# Cluster", "Cluster.md")
    assert build_graph_manifest([doc])["Cluster.md"]["type"] == "graph-cluster"


@pytest.mark.parametrize(
    "config,target,expected",
    [
        (GraphExpansionConfig(), {}, 1),
        (GraphExpansionConfig(max_extra_docs=0), {}, 0),
        (GraphExpansionConfig(max_hops=0), {}, 0),
        (GraphExpansionConfig(), {"agent_exposed": False}, 0),
        (GraphExpansionConfig(allow_hub_nodes=False), {"type": "graph-cluster"}, 0),
        (GraphExpansionConfig(allow_hub_nodes=False), {"type": "agent-role-index"}, 0),
        (GraphExpansionConfig(allow_hub_nodes=True), {"type": "graph-cluster"}, 1),
    ],
)
def test_expansion_controls(config, target, expected):
    seed = Chunk("seed", "seed", "Seed.md", "Seed", "source", {})
    neighbor = Chunk("target", "target", "Target.md", "Target", "evidence", {})
    nodes = {"Seed.md": {"links_out": ["Target"]}, "Target.md": target}
    hits = GraphExpander(nodes, [seed, neighbor], config).expand([SearchHit(seed, 1.0, "test")], {})
    assert len(hits) == expected
