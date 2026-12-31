"""Phase 2 validation tests (plan, Phase 2 table): environment, GIN vs PyG, masking, metrics,
determinism, plus streams, parameter matching and Sup-GNN decoding."""
import networkx as nx
import numpy as np
import pytest
import torch

from cgrl.analysis import metrics as M
from cgrl.env.mvc_batched import BatchedMVCEnv, clustering
from cgrl.env.streams import ID_STRIDE, GraphPool, GraphStream
from cgrl.graphs.exact import is_cover
from cgrl.graphs.pools import to_adjacency
from cgrl.models.encoders import DenseGIN, NodeMLP, n_params
from cgrl.models.policy import ActorCritic, masked_entropy
from cgrl.rl.evaluate import rollout_covers
from cgrl.rl.ppo import PPOTrainer, sample_actions

PPO = dict(rollout_len=4, epochs=2, minibatches=2, lr=3e-4, weight_decay=1e-4, clip=0.2, entropy_coef=0.01,
           value_coef=0.5, gamma=1.0, gae_lambda=0.95, value_scale=60.0, max_grad_norm=0.5)


def rand_graphs(k, seed, lo=5, hi=60):
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < k:
        n = int(rng.integers(lo, hi + 1))
        G = nx.gnp_random_graph(n, float(rng.uniform(0.03, 0.3)), seed=int(rng.integers(1 << 30)))
        if G.number_of_edges():
            out.append(G)
    return out


class RefEnv:
    """Plain NetworkX reference environment."""
    def __init__(self, G):
        self.G, self.sel = G, set()

    def uncovered(self):
        return [(u, v) for u, v in self.G.edges() if u not in self.sel and v not in self.sel]

    def mask(self):
        unc = self.uncovered()
        m = np.zeros(60, bool)
        for u, v in unc:
            m[u] = m[v] = True
        return m

    def step(self, a):
        assert a not in self.sel
        self.sel.add(a)
        return -1.0, not self.uncovered()


def test_env_equivalence_with_networkx_reference():
    graphs = rand_graphs(1000, 0)
    A = torch.from_numpy(np.stack([to_adjacency(g, 60) for g in graphs]))
    n = torch.tensor([g.number_of_nodes() for g in graphs])
    env = BatchedMVCEnv(len(graphs), 60)
    env.load(A, n)
    refs = [RefEnv(g) for g in graphs]
    rng = np.random.default_rng(1)
    finished = np.zeros(len(graphs), bool)
    for _ in range(61):
        x, R, valid, mask = env.observe()
        acts = np.zeros(len(graphs), dtype=np.int64)
        for i, ref in enumerate(refs):
            if finished[i]:
                continue
            m = ref.mask()
            assert np.array_equal(mask[i].numpy(), m), i
            assert np.array_equal(x[i, :, 1].numpy() * 16,
                                  [sum(1 for u in ref.G.neighbors(v) if u not in ref.sel) if v not in ref.sel and v < ref.G.number_of_nodes() else 0 for v in range(60)])
            acts[i] = rng.choice(np.nonzero(m)[0])
        r, done, _, lens = env.step(torch.from_numpy(acts))
        for i, ref in enumerate(refs):
            if finished[i]:
                assert r[i] == 0 and not done[i]
                continue
            rr, dd = ref.step(int(acts[i]))
            assert r[i] == rr and bool(done[i]) == dd
            if dd:
                finished[i] = True
                assert lens[i] == len(ref.sel)
        if finished.all():
            break
    assert finished.all()
    for i, ref in enumerate(refs):
        cov = env.sel[i].numpy()
        assert set(np.nonzero(cov)[0]) == ref.sel
        assert is_cover(to_adjacency(ref.G, 60), cov)


def test_training_mode_autoreset_and_lengths():
    pool = GraphPool.from_graphs("t", rand_graphs(50, 2, 20, 40), 60)
    env = BatchedMVCEnv(32, 60, stream=GraphStream([pool], seed=0))
    gen = torch.Generator().manual_seed(0)
    n_done = 0
    for _ in range(300):
        x, R, valid, mask = env.observe()
        assert mask.any(1).all()                       # every slot always has a legal action
        logits = torch.zeros(32, 60).masked_fill(~mask, -1e9)
        before = env.sel.sum(1)
        r, done, ids, lens = env.step(sample_actions(logits, gen))
        assert torch.equal(lens[done], before[done] + 1)
        assert (env.sel[done].sum(1) == 0).all()      # reset slots start empty
        n_done += int(done.sum())
    assert n_done > 50


def test_stream_mixture_and_signature_lookup():
    a = GraphPool.from_graphs("a", rand_graphs(20, 3, 20, 30), 60)
    b = GraphPool.from_graphs("b", rand_graphs(20, 4, 40, 60), 60)
    s = GraphStream([a, b], seed=0, weights=[0.25, 0.75])
    A, n, cl, ids = s.sample(4000)
    frac_b = float((ids // ID_STRIDE == 1).float().mean())
    assert abs(frac_b - 0.75) < 0.03
    from_b = ids // ID_STRIDE == 1
    assert (n[from_b] >= 40).all() and (n[~from_b] <= 30).all()
    assert torch.equal(s.signatures(ids[:5]), torch.stack([(b if i // ID_STRIDE else a).sig[i % ID_STRIDE] for i in ids[:5]]))
    assert torch.allclose(cl, clustering(A))
    s1, s2 = GraphStream([a, b], seed=9), GraphStream([a, b], seed=9)
    assert torch.equal(s1.sample(100)[3], s2.sample(100)[3])


def test_clustering_matches_networkx():
    g = rand_graphs(1, 5, 30, 30)[0]
    c = clustering(torch.from_numpy(to_adjacency(g, 60))[None])[0]
    ref = nx.clustering(g)
    assert np.allclose(c[:30].numpy(), [ref[v] for v in range(30)], atol=1e-6)


def test_gin_aggregation_matches_pyg():
    pyg = pytest.importorskip("torch_geometric")
    from torch_geometric.nn import GINConv
    torch.manual_seed(0)
    graphs = rand_graphs(20, 6, 10, 60)
    gin = DenseGIN()
    with torch.no_grad():
        gin.net.eps.copy_(torch.tensor([0.3, -0.2, 0.7]))
    for g in graphs:
        n = g.number_of_nodes()
        A = torch.from_numpy(to_adjacency(g, 60))[None]
        h = torch.randn(1, 60, 64)
        h[:, n:] = 0
        for l in range(3):
            dense = gin.net.aggregate(h, A.float(), l)[0, :n]
            conv = GINConv(torch.nn.Identity(), eps=float(gin.net.eps[l].detach()), train_eps=False)
            ei = torch.tensor(list(g.edges()), dtype=torch.long).t()
            ei = torch.cat([ei, ei.flip(0)], 1)
            assert torch.allclose(dense, conv(h[0, :n], ei), atol=1e-5)
    # padded nodes are exactly zero in the encoder output, for both encoders
    for enc in (DenseGIN(), NodeMLP()):
        env = BatchedMVCEnv(len(graphs), 60)
        env.load(torch.from_numpy(np.stack([to_adjacency(g, 60) for g in graphs])),
                 torch.tensor([g.number_of_nodes() for g in graphs]))
        x, R, valid, _ = env.observe()
        out = enc(x, R, valid)
        assert (out[~valid] == 0).all()


def test_encoders_are_permutation_equivariant():
    torch.manual_seed(1)
    g = rand_graphs(1, 7, 40, 40)[0]
    A = to_adjacency(g, 60)
    perm = np.r_[np.random.default_rng(0).permutation(40), np.arange(40, 60)]
    for enc in (DenseGIN(), NodeMLP()):
        outs = []
        for P in (np.arange(60), perm):
            env = BatchedMVCEnv(1, 60)
            env.load(torch.from_numpy(A[np.ix_(P, P)])[None], torch.tensor([40]))
            outs.append(enc(*env.observe()[:3])[0])
        assert torch.allclose(outs[0][perm], outs[1], atol=1e-5)


def test_mlp_param_count_matches_gin():
    g, m = n_params(DenseGIN()), n_params(NodeMLP())
    assert abs(m - g) / g <= 0.10


def test_masking_actions_valid_and_invalid_logits_get_no_gradient():
    torch.manual_seed(0)
    pol = ActorCritic()
    pool = GraphPool.from_graphs("t", rand_graphs(30, 8, 20, 60), 60)
    env = BatchedMVCEnv(64, 60, stream=GraphStream([pool], seed=1))
    gen = torch.Generator().manual_seed(0)
    for _ in range(50):
        x, R, valid, mask = env.observe()
        logits, value, _ = pol(x, R, valid, mask)
        a = sample_actions(logits, gen)
        assert mask[torch.arange(64), a].all()
        env.step(a)
    x, R, valid, mask = env.observe()
    raw = pol.actor(pol.embed(x, R, valid)).squeeze(-1)
    raw.retain_grad()
    logits = raw.masked_fill(~mask, -1e9)
    a = sample_actions(logits, gen)
    loss = -torch.log_softmax(logits, -1).gather(-1, a[:, None]).mean() - masked_entropy(logits, mask).mean()
    loss.backward()
    assert torch.isfinite(loss)
    assert (raw.grad[~mask] == 0).all()


def test_metrics_on_hand_computed_matrix():
    P = np.array([[0.90, 0.50, 0.40],
                  [0.70, 0.95, 0.60],
                  [0.80, 0.85, 0.97]])
    assert M.average_performance(P) == pytest.approx((0.80 + 0.85 + 0.97) / 3)
    # j=0: max(0.90, 0.70) - 0.80 = 0.10; j=1: 0.95 - 0.85 = 0.10
    assert M.average_forgetting(P) == pytest.approx(0.10)
    assert M.plasticity(P) == pytest.approx((0.90 + 0.95 + 0.97) / 3)
    assert M.zero_shot_transfer(P) == pytest.approx((0.50 + 0.60) / 2)
    assert M.average_max_forgetting(np.array([0.90, 0.95]), [np.array([0.70, 0.80]), np.array([0.85])]) == pytest.approx((0.20 + 0.10) / 2)
    assert M.average_max_forgetting(np.array([0.5]), [np.array([0.6])]) == 0.0
    assert M.auc([0, 100], [0.0, 1.0], 0, 100) == pytest.approx(0.5)
    assert M.forward_transfer([0.8, 0.9], [0.6, 0.9]) == pytest.approx((0.5 + 0.0) / 2)
    assert M.adaptation_speed([25e3, 50e3, 75e3], [0.5, 0.85, 0.95], 1.0) == 75e3
    assert M.adaptation_speed([25e3], [0.1], 1.0) == 500_000
    d = M.detection_quality([100, 200], [50, 120, 130, 260], total=1_000_000)
    assert d["delays"] == [20, 60] and d["missed"] == 0 and d["false_alarms"] == 2
    d = M.detection_quality([100, 200], [150], total=500_000)
    assert d["missed"] == 1 and d["false_alarms_per_1e6"] == 0
    assert M.effective_rank(np.diag([1.0, 1.0, 0.0])) == 2
    acts = np.ones((10, 4)); acts[:, 3] = 0
    assert M.dormant_fraction(acts) == 0.25


def _train_once(seed):
    torch.manual_seed(seed)
    pol = ActorCritic()
    pool = GraphPool.from_graphs("t", rand_graphs(30, 9, 20, 40), 60)
    env = BatchedMVCEnv(16, 60, stream=GraphStream([pool], seed=seed))
    tr = PPOTrainer(pol, env, PPO, seed=seed)
    hist = tr.train(10 * 4 * 16)
    return pol, hist


def test_determinism_first_10_updates():
    p1, h1 = _train_once(3)
    p2, h2 = _train_once(3)
    assert len(h1) == 10
    for a, b in zip(p1.parameters(), p2.parameters()):
        assert torch.equal(a, b)
    assert [h["pg"] for h in h1] == [h["pg"] for h in h2]
    p3, _ = _train_once(4)
    assert not all(torch.equal(a, b) for a, b in zip(p1.parameters(), p3.parameters()))


def test_ppo_stats_finite_and_mlp_trains():
    torch.manual_seed(0)
    pool = GraphPool.from_graphs("t", rand_graphs(30, 10, 20, 40), 60)
    for enc in ("gin_dense", "mlp_node"):
        tr = PPOTrainer(ActorCritic(enc), BatchedMVCEnv(16, 60, stream=GraphStream([pool], seed=0)), PPO, seed=0)
        for h in tr.train(3 * 4 * 16):
            assert all(np.isfinite(v) for k, v in h.items() if k != "mean_episode_len")


def test_sup_gnn_trains_and_decodes_valid_covers():
    from cgrl.supervised.sup_gnn import SupGNN, decode_covers, train_epochs
    from cgrl.graphs.exact import exact_mvc
    graphs = rand_graphs(40, 11, 15, 30)
    pool = GraphPool.from_graphs("s", graphs, 60)
    covers = []
    for g in graphs:
        k = g.number_of_nodes()
        c, *_ = exact_mvc(to_adjacency(g, k))
        covers.append(np.r_[c, np.zeros(60 - k, bool)])
    pool.cover = torch.from_numpy(np.stack(covers))
    model = SupGNN()
    _, losses = train_epochs(model, [pool], epochs=3, batch=16, seed=0)
    assert np.mean(losses[-5:]) < losses[0]
    sizes = decode_covers(model, pool.A, pool.n)
    for i, g in enumerate(graphs):
        assert sizes[i] >= covers[i].sum()


def test_rollout_covers_are_valid():
    graphs = rand_graphs(30, 12)
    pool = GraphPool.from_graphs("e", graphs, 60)
    env = BatchedMVCEnv(30, 60); env.load(pool.A, pool.n)
    sizes = rollout_covers(ActorCritic(), pool.A, pool.n)
    assert (sizes > 0).all()
