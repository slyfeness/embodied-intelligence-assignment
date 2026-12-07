"""Load the actual RSL-RL actor and keep its trained observation normalizer."""
import torch
from rsl_rl.modules import ActorCritic
from tensordict import TensorDict

from learning.train_rsl_rl import get_rl_config

DEVICE = "cuda:0"


def load_actor(checkpoint, device=DEVICE):
    train = get_rl_config("Go1JoystickFlatTerrain")
    cfg = train.policy.to_dict()
    cfg.pop("class_name")
    cfg["actor_obs_normalization"] = True
    cfg["critic_obs_normalization"] = True
    zero = TensorDict({"state": torch.zeros(1, 48), "privileged_state": torch.zeros(1, 123)}, batch_size=[1])
    actor = ActorCritic(zero, {"policy": ["state"], "critic": ["privileged_state"]}, 12, **cfg)
    model = torch.load(checkpoint, map_location="cpu", weights_only=False)
    actor.load_state_dict(model["model_state_dict"])
    actor.eval().to(device)
    return actor


def policy_input(inputs):
    return TensorDict({"state": inputs}, batch_size=[inputs.shape[0]])

