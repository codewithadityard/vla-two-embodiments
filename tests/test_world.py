"""Experiment W torch tests (docs/world_loss_plan.md, T2-T6). Kaggle CPU session; skipped on the laptop (no torch).
T6 also needs transformers and the Hub (pinned processor + model config only, no weights)."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from minivla import cache  # noqa: E402
from minivla.config import load_config  # noqa: E402
from minivla.expert import ActionExpert  # noqa: E402
from minivla.heads import FlowMatchingHead  # noqa: E402
from minivla.world import IMAGE_TOKENS, WorldData, WorldExpert, WorldFlowHead, pool_targets  # noqa: E402

DEV = "cpu"
B, T, F, NW = 4, 12, 32, 6  # batch, memory tokens, feature dim (= target dim here), world queries
SIZE = dict(chunk=50, d=64, layers=2, heads=4, ffn=128, flow=True)


def make_pair(seed=0, dropout=0.0):
    """A's expert and W's expert, each built right after torch.manual_seed(seed)."""
    torch.manual_seed(seed)
    a = ActionExpert(F, T, dropout=dropout, **SIZE)
    torch.manual_seed(seed)
    w = WorldExpert(F, T, n_world=NW, target_dim=F, dropout=dropout, **SIZE)
    return a, w


def inputs(seed=0, b=B):
    g = torch.Generator().manual_seed(seed)
    feats = torch.randn(b, T, F, generator=g)
    mask = torch.ones(b, T, dtype=torch.bool)
    mask[:, -3:] = False
    state = torch.randn(b, 8, generator=g)
    actions = torch.randn(b, 50, 7, generator=g)
    pad = torch.zeros(b, 50, dtype=torch.bool)
    pad[:, -10:] = True
    target = torch.nn.functional.layer_norm(torch.randn(b, NW, F, generator=g), (F,))
    x_t, t = torch.randn(b, 50, 7, generator=g), torch.rand(b, generator=g)
    return feats, mask, state, actions, pad, target, x_t, t


# ---- T2: without the world parts (and lambda = 0) W is A ----

def test_world_off_is_A_weights_and_outputs():
    a, w = make_pair()
    wsd = w.state_dict()
    assert all(torch.equal(v, wsd[k]) for k, v in a.state_dict().items())  # same init for all of A's weights
    feats, mask, state, _, _, _, x_t, t = inputs()
    assert torch.equal(a.eval()(feats, mask, state, x_t, t), w.eval()(feats, mask, state, x_t, t))


def test_lambda0_world_off_loss_and_training_equal_A():
    """Same seed -> identical losses over 5 training steps with dropout on (world parts off, lambda = 0)."""
    def run(model, head):
        torch.manual_seed(1)
        feats, mask, state, actions, pad, *_ = inputs()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        out = []
        for _ in range(5):
            loss = head.loss(model, feats, mask, state, actions, pad)
            opt.zero_grad()
            loss.backward()
            opt.step()
            out.append(loss.item())
        return out

    a, w = make_pair(dropout=0.1)
    assert run(a.train(), FlowMatchingHead()) == run(w.train(), WorldFlowHead(0.0))


def test_lambda0_world_on_flow_loss_matches_A():
    a, w = make_pair()
    feats, mask, state, actions, pad, target, x_t, t = inputs()
    noise = torch.randn_like(actions)
    ref = FlowMatchingHead().loss(a.eval(), feats, mask, state, actions, pad, noise=noise, t=t)
    total, flow, world = WorldFlowHead(0.0).loss(w.eval(), feats, mask, state, actions, pad, target, noise=noise, t=t)
    assert torch.equal(total, flow) and world > 0
    torch.testing.assert_close(flow, ref, rtol=0, atol=1e-5)


# ---- T3: action outputs never see world queries or clean actions ----

def test_actions_do_not_depend_on_world_queries_or_clean_actions():
    _, w = make_pair()
    w.eval()
    feats, mask, state, actions, pad, _, x_t, t = inputs()
    act1, world1 = w(feats, mask, state, x_t, t, clean=actions, clean_pad=pad)
    act_off = w(feats, mask, state, x_t, t)
    torch.testing.assert_close(act1, act_off, rtol=0, atol=1e-5)  # world on vs off: same up to float rounding
    act2, world2 = w(feats, mask, state, x_t, t, clean=torch.randn_like(actions), clean_pad=pad)
    assert torch.equal(act1, act2) and not torch.allclose(world1, world2)  # clean actions reach the world head only
    with torch.no_grad():
        w.world_query.normal_()
    act3, world3 = w(feats, mask, state, x_t, t, clean=actions, clean_pad=pad)
    assert torch.equal(act1, act3) and not torch.allclose(world1, world3)


def test_action_gradient_is_zero_for_world_parts():
    _, w = make_pair()
    feats, mask, state, actions, pad, _, x_t, t = inputs()
    clean = actions.clone().requires_grad_(True)
    act, _ = w.eval()(feats, mask, state, x_t, t, clean=clean, clean_pad=pad)
    act.square().sum().backward()
    for g in [clean.grad, w.world_query.grad, w.clean_act_in.weight.grad, w.clean_act_pos.grad]:
        assert g is None or torch.all(g == 0)
    assert w.query_pos.grad.abs().sum() > 0  # the action path itself does get gradients


# ---- T4: targets ----

def test_pool_targets_layout_and_normalisation():
    x = torch.randn(2, 128, 960, requires_grad=True)
    y = pool_targets(x, 2)
    assert y.shape == (2, 32, 960) and not y.requires_grad and y.grad_fn is None
    grid = x.detach().reshape(2, 2, 8, 8, 960)  # [B, camera, row, col, D]
    for cam in range(2):
        for i in range(4):
            for j in range(4):
                cell = grid[:, cam, 2 * i:2 * i + 2, 2 * j:2 * j + 2].mean((1, 2))
                want = (cell - cell.mean(-1, keepdim=True)) / torch.sqrt(cell.var(-1, unbiased=False, keepdim=True) + 1e-5)
                torch.testing.assert_close(y[:, cam * 16 + i * 4 + j], want, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(y.mean(-1), torch.zeros(2, 32), rtol=0, atol=1e-5)
    torch.testing.assert_close(y.square().mean(-1), torch.ones(2, 32), rtol=0, atol=1e-3)


def test_world_data_targets_come_from_the_future_frame(tmp_path):
    n, P, dim = 6, 134, 960
    rng = np.random.default_rng(0)
    prefix = rng.standard_normal((n, P, dim)).astype(np.float16)
    arrays = cache.create(tmp_path, n, P, 3, dim, {})
    cache.write_rows(arrays, np.arange(n), prefix, np.ones((n, 2, dim), np.float16), np.ones((n, 2), bool), np.arange(n))
    for arr in arrays.values():
        arr.flush()
    frames = {"index": np.arange(n), "episode_index": np.array([0, 0, 0, 0, 1, 1]),
              "state": np.zeros((n, 8), np.float32), "action": np.zeros((n, 7), np.float32)}
    stats = {k: {"mean": [0.0] * m, "std": [1.0] * m} for k, m in [("state", 8), ("action", 7)]}
    d = WorldData(tmp_path, frames, stats, True, 4, DEV, horizon=2, pool=2, warm=False)
    *_, target = d.train_batch([4, 0, 1, 3])  # sorted inside: rows 0, 1, 3, 4 -> future 2, 3, 3, 5
    want = pool_targets(torch.from_numpy(prefix[[2, 3, 3, 5]][:, IMAGE_TOKENS]), 2)
    assert target.shape == (4, 32, dim) and not target.requires_grad
    assert torch.equal(target, want)
    assert d.clamped.tolist() == [False, False, True, True, True, True]


# ---- T5: overfit a tiny batch (the rule of tests/test_expert.py: last 100 steps <= 10 % of the first step) ----

def test_world_model_overfits_tiny_batch_both_losses():
    torch.manual_seed(0)
    feats, mask, state, actions, pad, target, _, _ = inputs(b=8)
    _, w = make_pair()
    head = WorldFlowHead(1.0)
    opt = torch.optim.AdamW(w.parameters(), lr=1e-3)
    flows, worlds = [], []
    for _ in range(3000):
        loss, flow, world = head.loss(w, feats, mask, state, actions, pad, target)
        opt.zero_grad()
        loss.backward()
        opt.step()
        flows.append(flow.item())
        worlds.append(world.item())
    assert np.mean(flows[-100:]) <= 0.1 * flows[0], (flows[0], np.mean(flows[-100:]))
    assert np.mean(worlds[-100:]) <= 0.1 * worlds[0], (worlds[0], np.mean(worlds[-100:]))


# ---- T6: token layout of the pinned backbone (processor + config from the Hub, no weights) ----

BACKBONE = load_config("configs/base.yaml")["backbone"]


def test_image_token_positions_in_the_prefix():
    transformers = pytest.importorskip("transformers")
    from minivla.backbone import make_processor, tokenize
    conf = transformers.AutoConfig.from_pretrained(BACKBONE["name"], revision=BACKBONE["revision"])
    proc = make_processor(BACKBONE["name"], BACKBONE["revision"])
    blank = np.zeros((256, 256, 3), np.uint8)
    ids = tokenize(proc, [blank], [blank], [""])["input_ids"][0].numpy()
    assert len(ids) == 134
    assert np.array_equal(np.flatnonzero(ids == conf.image_token_id), IMAGE_TOKENS)


def test_image_tokens_are_a_row_major_8x8_grid():
    """Feed the pinned connector's pixel shuffle a 32 x 32 grid whose features are (row, col): token k must hold
    exactly the 4 x 4 patches of cell (k // 8, k % 8)."""
    transformers = pytest.importorskip("transformers")
    from transformers.models.smolvlm.modeling_smolvlm import SmolVLMConnector
    conf = transformers.AutoConfig.from_pretrained(BACKBONE["name"], revision=BACKBONE["revision"])
    s, n = conf.scale_factor, conf.vision_config.image_size // conf.vision_config.patch_size
    assert (s, n) == (4, 32)
    r, c = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij")
    x = torch.stack([r, c], dim=-1).reshape(1, n * n, 2).float()
    y = SmolVLMConnector(conf).pixel_shuffle(x, s).reshape(n * n // s ** 2, s * s, 2)  # token, patch, (row, col)
    k = torch.arange(64)[:, None]
    assert y.shape[0] == 64
    assert torch.all(y[..., 0] // s == k // 8) and torch.all(y[..., 1] // s == k % 8)
    assert all(len({tuple(p) for p in y[i].tolist()}) == 16 for i in range(64))  # 16 distinct patches per token
