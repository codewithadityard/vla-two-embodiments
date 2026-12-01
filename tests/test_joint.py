"""P3-3 joint-model tests (torch; run on a Kaggle CPU session, skipped on the laptop)."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from minivla.config import load_config  # noqa: E402
from minivla.expert import JointExpert  # noqa: E402
from minivla.heads import FlowMatchingHead, RegressionHead, masked_mean  # noqa: E402
from minivla.joint import LIBERO, MT10, JointData, JointPolicy, half_half, to_full_layout  # noqa: E402
from minivla.train import train, val_l1, zero_baseline_l1  # noqa: E402

P, N_TEXT, F, CHUNK = 10, 3, 16, 10   # full prefix 10 tokens + 3 text slots (stand-ins for 134 + 9)
DROP = [4, 5, 6]                      # stand-in for MT10's left-out wrist-token positions
KEEP = [i for i in range(P) if i not in DROP]
B = 8                                  # rows 0-3 LIBERO, 4-7 MT10


def make(design, flow=True, seed=0):
    torch.manual_seed(seed)
    return JointExpert(F, P + N_TEXT, design, [8, 4], [7, 4], chunk=CHUNK, d=32, layers=2, heads=4, ffn=64,
                       dropout=0.0, flow=flow)


def inputs(seed=0):
    """A mixed batch as JointData gives it: padded state/actions, dims, emb (LIBERO rows first)."""
    g = torch.Generator().manual_seed(seed)
    feats = torch.randn(B, P + N_TEXT, F, generator=g)
    mask = torch.ones(B, P + N_TEXT, dtype=torch.bool)
    emb = torch.tensor([LIBERO] * 4 + [MT10] * 4)
    mask[emb == MT10, 4:7] = False
    state, actions = torch.randn(B, 8, generator=g), torch.randn(B, CHUNK, 7, generator=g)
    state[emb == MT10, 4:], actions[emb == MT10, :, 4:] = 0, 0
    dims = torch.ones(B, 7, dtype=torch.bool)
    dims[emb == MT10, 4:] = False
    pad = torch.zeros(B, CHUNK, dtype=torch.bool)
    pad[:, -2:] = True
    return feats, mask, state, actions, pad, dims, emb


@pytest.mark.parametrize("design", ["shared", "sep"])
def test_output_shape(design):
    feats, mask, state, actions, _, _, emb = inputs()
    out = make(design)(feats, mask, state, actions, torch.rand(B), emb=emb)
    assert out.shape == (B, CHUNK, 7)
    if design == "sep":  # MT10 rows: outputs past its 4 action dims are exactly 0
        assert (out[emb == MT10, :, 4:] == 0).all()


def test_masked_mean_with_dims():
    err = torch.ones(2, 3, 4)
    err[1, :, 2:] = 100.0  # padded dims of row 1
    pad = torch.zeros(2, 3, dtype=torch.bool)
    dims = torch.tensor([[True] * 4, [True, True, False, False]])
    assert masked_mean(err, pad, dims).item() == 1.0


@pytest.mark.parametrize("design", ["shared", "sep"])
def test_padded_action_dims_give_no_loss_and_no_gradient(design):
    feats, mask, state, actions, pad, dims, emb = inputs()
    e, head = make(design), FlowMatchingHead()
    noise, t = torch.randn(B, CHUNK, 7, generator=torch.Generator().manual_seed(1)), torch.rand(B)
    l1 = head.loss(e, feats, mask, state, actions, pad, dims, emb, noise=noise, t=t)
    actions2 = actions.clone()
    actions2[emb == MT10, :, 4:] = 1000.0  # change only MT10's padded target dims
    assert torch.equal(l1, head.loss(e, feats, mask, state, actions2, pad, dims, emb, noise=noise, t=t))
    # gradient of the loss w.r.t. the expert's output is zero on padded dims
    out = e(feats, mask, state, emb=emb) if not e.flow else e(feats, mask, state, actions, t, emb=emb)
    out.retain_grad()
    masked_mean((out - actions) ** 2, pad, dims).backward()
    assert (out.grad[emb == MT10, :, 4:] == 0).all() and (out.grad[emb == LIBERO] != 0).any()


def test_sep_rows_use_only_their_robots_layers():
    feats, mask, state, actions, _, _, emb = inputs()
    e, t = make("sep").eval(), torch.rand(B)
    before = e(feats, mask, state, actions, t, emb=emb)
    with torch.no_grad():
        for layer in [e.out[LIBERO], e.state_in[LIBERO], e.act_in[LIBERO]]:
            layer.weight.add_(1.0)
    after = e(feats, mask, state, actions, t, emb=emb)
    assert torch.equal(before[emb == MT10], after[emb == MT10])
    assert not torch.allclose(before[emb == LIBERO], after[emb == LIBERO])


def test_shared_embodiment_token_is_used():
    feats, mask, state, actions, _, _, emb = inputs()
    e, t = make("shared").eval(), torch.rand(B)
    assert not torch.allclose(e(feats, mask, state, actions, t, emb=emb), e(feats, mask, state, actions, t, emb=1 - emb))


def test_full_layout_puts_tokens_back_and_masks_the_rest():
    g = torch.Generator().manual_seed(0)
    full = torch.randn(2, P + N_TEXT, F, generator=g)
    fmask = torch.rand(2, P + N_TEXT, generator=g) > 0.3
    stored = list(KEEP) + list(range(P, P + N_TEXT))  # what the MT10 cache holds: kept prefix + text
    out, m = to_full_layout(full[:, stored], fmask[:, stored], torch.tensor(KEEP), P)
    assert torch.equal(out[:, stored], full[:, stored]) and torch.equal(m[:, stored], fmask[:, stored])
    assert (out[:, DROP] == 0).all() and not m[:, DROP].any()


def test_half_half_sampler():
    rows, n_l = np.arange(100), 60
    a = half_half(np.random.default_rng(0), rows, n_l, 64)
    assert (a[:32] < n_l).all() and (a[32:] >= n_l).all()
    assert np.array_equal(a, half_half(np.random.default_rng(0), rows, n_l, 64))
    assert not np.array_equal(a, half_half(np.random.default_rng(1), rows, n_l, 64))


class FakePart:
    """Stands in for CachedData (fp32 features so it also runs on CPU without autocast)."""

    def __init__(self, n, n_prefix, state_dim, act_dim, seed, full_prefix=None):
        g = np.random.default_rng(seed)
        self.n_prefix, self.n_text, self.dim, self.device, self.warm, self.files = n_prefix, N_TEXT, F, "cpu", False, []
        self.feats = g.standard_normal((n, n_prefix + N_TEXT, F)).astype(np.float32)
        self.state = g.standard_normal((n, state_dim)).astype(np.float32)
        self.actions = g.standard_normal((n, CHUNK, act_dim)).astype(np.float32)
        self.meta = {"full_prefix_len": full_prefix or n_prefix, "prefix_keep_positions": KEEP}

    def batch(self, rows):
        rows = np.sort(rows)
        b = len(rows)
        pad = np.zeros((b, CHUNK), bool)
        pad[:, -2:] = True
        to = torch.from_numpy
        return (to(self.feats[rows]), torch.ones(b, self.n_prefix + N_TEXT, dtype=torch.bool), to(self.state[rows]),
                to(self.actions[rows]), to(pad))

    def describe(self):
        return "fake"


def fake_data():
    return JointData(FakePart(20, P, 8, 7, 0), FakePart(12, len(KEEP), 4, 4, 1, full_prefix=P), 8, 7)


def test_joint_batch_layout():
    d = fake_data()
    feats, mask, state, actions, pad, dims, emb = d.batch([25, 3, 21, 0])  # MT10 rows 5, 1; LIBERO rows 3, 0
    assert emb.tolist() == [LIBERO, LIBERO, MT10, MT10]
    assert torch.equal(feats[0], torch.from_numpy(d.parts[0].feats[0]))
    m = d.parts[1]
    assert torch.equal(feats[2, KEEP], torch.from_numpy(m.feats[1, :len(KEEP)]))   # MT10 row 1 back in place
    assert torch.equal(feats[2, P:], torch.from_numpy(m.feats[1, len(KEEP):]))     # its text tokens
    assert (feats[2:, DROP] == 0).all() and not mask[2:, DROP].any() and mask[:2].all()
    assert (state[2:, 4:] == 0).all() and (actions[2:, :, 4:] == 0).all()
    assert torch.equal(state[2, :4], torch.from_numpy(m.state[1]))
    assert dims[:2].all() and dims[2:, :4].all() and not dims[2:, 4:].any()


@pytest.mark.parametrize("design", ["shared", "sep"])
def test_train_loop_runs_on_joint_data(design, tmp_path):
    """The real train() / val_l1 / baseline on JointData (fake caches, CPU, a few steps)."""
    cfg = load_config(f"configs/runs/J_{design}_s0.yaml")
    cfg["model"].update(d_model=32, layers=1, heads=4, ffn=64, chunk=CHUNK)
    cfg["train"].update(batch=8, warmup=2, val_every=3)
    d = fake_data()
    rows, val = np.arange(32), np.array([1, 2, 22, 23])
    expert, head, hist = train(cfg, d, rows, val, 3, tmp_path / "m.csv", seed=0, log_every=1)
    assert [h[0] for h in hist] == [1, 2, 3] and hist[-1][2] != ""
    assert val_l1(expert, head, d, val, 0) == val_l1(expert, head, d, val, 0)  # fixed noise: same number
    assert zero_baseline_l1(d, val) > 0


@pytest.mark.parametrize("design", ["shared", "sep"])
def test_flow_overfits_tiny_mixed_batch(design):
    """Relative check as tests/test_expert.py: training loss falls to <= 10 % of the first step's."""
    torch.manual_seed(0)
    batch = inputs()
    e, head = make(design), FlowMatchingHead()
    opt = torch.optim.AdamW(e.parameters(), lr=1e-3)
    losses = []
    for _ in range(3000):
        loss = head.loss(e, *batch)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert sum(losses[-100:]) / 100 <= 0.1 * losses[0], (losses[0], sum(losses[-100:]) / 100)


class FakeBackbone:
    """encode() -> full prefix [1, P, F], text [1, 2, F], text mask [1, 2] (fixed values)."""

    def __init__(self):
        g = torch.Generator().manual_seed(3)
        self.pre, self.txt = torch.randn(1, P, F, generator=g), torch.randn(1, 2, F, generator=g)

    def encode(self, mains, wrists, instructions):
        return self.pre.clone(), self.txt.clone(), torch.ones(1, 2, dtype=torch.bool)


def test_policy_mt10_features_match_training_layout_and_chunk_dims():
    cfg = load_config("configs/runs/J_sep_s0.yaml")
    bb, e = FakeBackbone(), make("sep").eval()
    stats_m = {"state": {"mean": [0.0] * 4, "std": [1.0] * 4}, "action": {"mean": [0.0] * 4, "std": [2.0] * 4}}
    stats_l = {"state": {"mean": [0.0] * 8, "std": [1.0] * 8}, "action": {"mean": [0.0] * 7, "std": [1.0] * 7}}
    pol = JointPolicy(cfg, e, FlowMatchingHead(), bb, N_TEXT, stats_m, MT10, DROP)
    feats, fmask = pol.features(None, None, "x")
    # training layout: the cache stores the kept positions + text; to_full_layout puts them back
    text = torch.cat([bb.txt, torch.zeros(1, 1, F)], dim=1)
    tmask = torch.tensor([[True, True, False]])
    stored = torch.cat([bb.pre[:, KEEP], text], dim=1)
    smask = torch.cat([torch.ones(1, len(KEEP), dtype=torch.bool), tmask], dim=1)
    want, wmask = to_full_layout(stored, smask, torch.tensor(KEEP), P)
    assert torch.equal(feats, want) and torch.equal(fmask, wmask)
    g = torch.Generator().manual_seed(0)
    assert pol.chunk(None, None, np.zeros(4), "x", g).shape == (CHUNK, 4)
    pol_l = JointPolicy(cfg, e, FlowMatchingHead(), bb, N_TEXT, stats_l, LIBERO)
    assert pol_l.chunk(None, None, np.zeros(8), "x", g).shape == (CHUNK, 7)


def test_regression_head_accepts_joint_inputs():
    feats, mask, state, actions, pad, dims, emb = inputs()
    e = make("sep", flow=False)
    assert RegressionHead().loss(e, feats, mask, state, actions, pad, dims, emb).ndim == 0


@pytest.mark.parametrize("design", ["shared", "sep"])
def test_noisy_input_padded_dims_are_zero_in_training_and_after_every_euler_step(design):
    feats, mask, state, actions, pad, dims, emb = inputs()
    actions[emb == MT10, :, 4:] = 1000.0  # even non-zero padded targets must not reach the input
    e, head, seen = make(design), FlowMatchingHead(), []
    e.register_forward_pre_hook(lambda m, args: seen.append(args[3].detach().clone()))  # args[3] = noisy input x_t
    head.loss(e, feats, mask, state, actions, pad, dims, emb)
    out = head.predict(e.eval(), feats, mask, state, generator=torch.Generator().manual_seed(0), emb=emb, dims=dims)
    assert len(seen) == 1 + head.steps  # the training input + one input per Euler step
    for x in seen:
        assert (x[emb == MT10, :, 4:] == 0).all() and (x[emb == MT10, :, :4] != 0).any() and (x[emb == LIBERO] != 0).any()
    assert (out[emb == MT10, :, 4:] == 0).all()


class SpyHead:
    """Records what the policy feeds the expert at eval; predicts zeros."""

    def predict(self, expert, feats, mask, state, generator=None, emb=None, dims=None):
        self.got = (feats, mask, state, emb, dims)
        return torch.zeros(1, CHUNK, 7)


def test_train_and_eval_inputs_match_for_the_same_frame(tmp_path):
    """Two tiny real caches (CachedData) holding the fake backbone's output for every frame, raw state with non-zero
    mean. For the same frame, JointData (training) and JointPolicy (eval) must give the expert the same features,
    masks, state (normalized, then padded: padded dims exactly 0), robot id and action-dim mask."""
    from minivla import cache
    from minivla.train import CachedData

    bb = FakeBackbone()
    bb.pre, bb.txt = bb.pre.half().float(), bb.txt.half().float()  # values the fp16 cache stores exactly
    n = 6
    stats = {r: {"state": {"mean": [5.0] * sd, "std": [2.0] * sd}, "action": {"mean": [1.0] * ad, "std": [3.0] * ad}}
             for r, sd, ad in [(LIBERO, 8, 7), (MT10, 4, 4)]}
    raw_state = {LIBERO: np.full((n, 8), 9.0, np.float32), MT10: np.full((n, 4), 9.0, np.float32)}
    parts = []
    for r, keep in [(LIBERO, None), (MT10, KEEP)]:
        meta = {} if keep is None else {"full_prefix_len": P, "prefix_keep_positions": KEEP}
        arrays = cache.create(tmp_path / str(r), n, P if keep is None else len(KEEP), N_TEXT, F, meta)
        for i in range(n):
            cache.write_rows(arrays, [i], bb.pre.numpy(), bb.txt.numpy(), np.ones((1, 2), bool), [i], keep=keep)
        for a in arrays.values():
            a.flush()
        ad = 7 if r == LIBERO else 4
        frames = {"index": np.arange(n), "episode_index": np.zeros(n, np.int64), "state": raw_state[r],
                  "action": np.ones((n, ad), np.float32)}
        parts.append(CachedData(tmp_path / str(r), frames, stats[r], True, CHUNK, "cpu", warm=False))
    d = JointData(parts[0], parts[1], 8, 7)
    cfg = load_config("configs/runs/J_shared_s0.yaml")
    for r, row, drop in [(LIBERO, 2, ()), (MT10, d.n_l + 2, DROP)]:
        feats, mask, state, _, _, dims, emb = d.batch([row])
        spy = SpyHead()
        JointPolicy(cfg, make("shared"), spy, bb, N_TEXT, stats[r], r, drop).chunk(
            None, None, raw_state[r][2], "x", torch.Generator().manual_seed(0))
        f2, m2, s2, e2, dims2 = spy.got
        assert torch.equal(feats.float(), f2) and torch.equal(mask, m2)
        assert torch.equal(state, s2) and torch.equal(emb, e2) and torch.equal(dims, dims2)
        sd = 8 if r == LIBERO else 4
        assert torch.allclose(state[0, :sd], torch.full((sd,), 2.0)) and (state[0, sd:] == 0).all()
