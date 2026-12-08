"""Reference policy lerobot/smolvla_libero run through our eval loop (docs/smolvla_ref_plan.md). Kaggle only.

Everything SmolVLA-specific is LeRobot's own code at the pinned commit: the policy, its pre/post-processors and the
env processors, built as lerobot-eval's eval_main builds them. This file only passes data between our loop
(minivla/eval_libero.py, unchanged) and those objects, in the order of lerobot-eval's rollout().
The only change: the flow noise comes from the episode's own generator instead of the global torch RNG.
"""
import json
from importlib import metadata
from pathlib import Path

import numpy as np
import torch

ACTION = "action"


def libero_env_cfg(ref):
    """LeRobot's LIBERO env config, cameras at our size (D1)."""
    from lerobot.envs.configs import LiberoEnvConfig
    return LiberoEnvConfig(task="libero_goal", observation_height=ref["camera_size"],
                           observation_width=ref["camera_size"])


def load_reference(ref, device):
    """(policy, preprocessor, postprocessor, env_preprocessor, env_postprocessor), as in lerobot-eval's eval_main."""
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.envs.factory import make_env_pre_post_processors
    from lerobot.policies import make_policy, make_pre_post_processors
    # as EvalPipelineConfig.__post_init__ with --policy.path, --policy.pretrained_revision, --policy.device
    cfg = PreTrainedConfig.from_pretrained(ref["repo_id"], revision=ref["revision"], cli_overrides=[f"--device={device}"])
    cfg.pretrained_path = Path(ref["repo_id"])
    env_cfg = libero_env_cfg(ref)
    env_pre, env_post = make_env_pre_post_processors(env_cfg=env_cfg, policy_cfg=cfg)
    policy = make_policy(cfg=cfg, env_cfg=env_cfg, rename_map=ref["rename_map"])
    policy.eval()
    pre, post = make_pre_post_processors(
        policy_cfg=cfg, pretrained_path=cfg.pretrained_path, pretrained_revision=cfg.pretrained_revision,
        preprocessor_overrides={"device_processor": {"device": str(policy.config.device)},
                                "rename_observations_processor": {"rename_map": ref["rename_map"]}})
    return policy, pre, post, env_pre, env_post


def lerobot_batch(obs, instruction, env_pre, pre):
    """Batched canonical observation (numpy, LeRobot keys) -> what SmolVLA receives (rollout()'s steps and order)."""
    from lerobot.envs.utils import prepare_canonical_observation
    batch = prepare_canonical_observation(obs)
    batch["task"] = [instruction]
    return pre(env_pre(batch))


def to_env_action(action, post, env_post):
    """Policy output -> numpy action for env.step, as in rollout()."""
    from lerobot.processor import policy_output_to_transition, transition_to_policy_action
    action = post(transition_to_policy_action(policy_output_to_transition(action)))
    return env_post({ACTION: action})[ACTION].to("cpu").numpy()


def draw_noise(policy, generator):
    """Flow noise for one chunk: standard normal (as SmolVLA's sample_noise), from the episode's generator."""
    c = policy.config
    return torch.normal(0.0, 1.0, (1, c.chunk_size, c.max_action_dim), generator=generator, device=generator.device)


class SmolVLAPolicy:
    """Our Policy.chunk interface around LeRobot's SmolVLA. The probe reads `batches` (first preprocessed
    observation of each chunk) and `chunks` (every chunk returned)."""

    def __init__(self, parts, n_action_steps):
        self.policy, self.pre, self.post, self.env_pre, self.env_post = parts
        if n_action_steps != self.policy.config.n_action_steps:
            raise ValueError(f"n_action_steps {n_action_steps} != SmolVLA's {self.policy.config.n_action_steps}")
        self.n = n_action_steps
        self.batches, self.chunks = [], []

    def preprocess(self, main, wrist, state, instruction):
        """Our loop's observation (one env, LeRobot keys, canonical) -> SmolVLA's input batch."""
        obs = {"observation.images.image": np.ascontiguousarray(main[None]),
               "observation.images.image2": np.ascontiguousarray(wrist[None]),
               "observation.state": np.asarray(state, np.float32)[None]}
        return lerobot_batch(obs, instruction, self.env_pre, self.pre)

    @torch.no_grad()
    def chunk(self, main, wrist, state, instruction, generator):
        batch = self.preprocess(main, wrist, state, instruction)
        self.batches.append({k: v.clone() if torch.is_tensor(v) else v for k, v in batch.items()})
        self.policy.reset()
        # the first call fills SmolVLA's queue with n actions; the next calls only pop it (n_obs_steps = 1)
        actions = [to_env_action(self.policy.select_action(batch, noise=draw_noise(self.policy, generator) if i == 0
                                                           else None), self.post, self.env_post)[0]
                   for i in range(self.n)]
        self.chunks.append(np.stack(actions))
        return self.chunks[-1]


def record_resets(log):
    """Patch LiberoEnv.reset to log (task, init_state_id, seed, init state) of every reset, in our loop and in
    LeRobot's own vector env alike (K1). Returns the original reset."""
    from lerobot.sim.integrations.libero import LiberoEnv
    original = LiberoEnv.reset

    def reset(self, seed=None, **kwargs):
        states = self._init_states
        log.append({"task": self.task_id, "init_state_id": self.init_state_id, "seed": seed,
                    "init_state": None if states is None else np.array(states[self.init_state_id % len(states)])})
        return original(self, seed=seed, **kwargs)

    LiberoEnv.reset = reset
    return original


def lerobot_env(ref, task):
    """LeRobot's own LIBERO vector env (one env) for one task, cameras at our size."""
    from lerobot.envs.factory import make_task_env
    return make_task_env(libero_env_cfg(ref), "libero_goal", task, n_envs=1)


def lerobot_rollout(parts, env, seed, generator):
    """One episode with LeRobot's own rollout(); select_action is LeRobot's, only the noise comes from `generator`.
    Returns (actions [steps, 7], success)."""
    from lerobot.scripts.lerobot_eval import rollout
    policy, pre, post, env_pre, env_post = parts
    original = policy.select_action

    def select_action(batch):
        noise = draw_noise(policy, generator) if policy._check_get_actions_condition() else None
        return original(batch, noise=noise)

    policy.select_action = select_action
    try:
        with torch.no_grad():
            ret = rollout(env, policy, env_pre, env_post, pre, post, seeds=[seed])
    finally:
        del policy.select_action  # back to the class method
    return ret[ACTION][0].numpy(), bool(ret["success"][0].any())


def lerobot_commit():
    """Commit of the installed LeRobot (pip's direct_url.json), or None."""
    text = metadata.distribution("lerobot").read_text("direct_url.json")
    return json.loads(text).get("vcs_info", {}).get("commit_id") if text else None
