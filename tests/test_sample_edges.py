"""Edge sampling: the right number of edges goes, and only edges of the graph come back."""
import torch

from src.models import build_model
from src.train import sample_edges

# node 0 has four incoming edges, node 1 has two, node 2 has one
EDGES = torch.tensor([[1, 2, 3, 4, 0, 2, 0], [0, 0, 0, 0, 1, 1, 2]])


def _pairs(edge_index):
    return [tuple(pair) for pair in edge_index.t().tolist()]


def test_without_options_the_edges_and_the_random_state_are_untouched():
    state = torch.get_rng_state()
    assert sample_edges(EDGES) is EDGES
    assert torch.equal(torch.get_rng_state(), state)  # so the committed runs still reproduce


def test_fanout_caps_incoming_edges_per_node():
    torch.manual_seed(0)
    seen = set()
    for _ in range(50):
        kept = sample_edges(EDGES, fanout=2)
        assert torch.bincount(kept[1]).tolist() == [2, 2, 1]
        assert len(set(_pairs(kept))) == 5 and set(_pairs(kept)) <= set(_pairs(EDGES))
        seen |= set(_pairs(kept))
    assert seen == set(_pairs(EDGES))  # every edge gets its turn


def test_drop_edge_removes_about_its_share():
    torch.manual_seed(0)
    many = EDGES.repeat(1, 2000)
    assert abs(sample_edges(many, drop_edge=0.3).size(1) / many.size(1) - 0.7) < 0.02


def test_sage_uses_the_edges_and_its_own_features():
    model = build_model("sage", in_channels=3).eval()
    x = torch.randn(5, 3)
    alone = torch.empty(2, 0, dtype=torch.long)
    assert model(x, EDGES).shape == (5, 2)
    assert not torch.allclose(model(x, EDGES)[0], model(x, alone)[0])
    assert not torch.allclose(model(x, alone)[0], model(x + 1, alone)[0])
