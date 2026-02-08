import argparse
from functools import partial

import gym
import minihack
import torch
from omegaconf import OmegaConf
from stable_baselines3 import DQN
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.torch_layers import MlpExtractor
from gym.wrappers import FlattenObservation
import torch.nn as nn
import numpy as np
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from gym.wrappers import TimeLimit
import wandb
from wandb.integration.sb3 import WandbCallback
from stable_baselines3.common.callbacks import BaseCallback

from garagei.torch.modules.with_encoder import MiniHackEncoder

class LogQValuesCallback(BaseCallback):
    def __init__(self, log_freq=1000, verbose=0):
        super(LogQValuesCallback, self).__init__(verbose)
        self.log_freq = log_freq

    def _on_step(self) -> bool:
        # Access the features extractor network
        if self.n_calls % self.log_freq == 0:
            if isinstance(self.model, DQN):
                observations = self.locals["new_obs"]
                with torch.no_grad():
                    new_obs = dict()
                    for key in observations:
                        new_obs[key] = torch.from_numpy(observations[key]).to(self.model.device)
                    q_values = self.model.q_net(new_obs).cpu().numpy()
                    max_q_value = q_values.max()

                # Log Q values to wandb
                wandb.log({"max_q_value": max_q_value, "min_q_value": q_values.min(), "mean_q_value": q_values.mean()})

        return True

class GlyphsObservationWrapper(gym.ObservationWrapper):
    def __init__(self, env):
        super(GlyphsObservationWrapper, self).__init__(env)
        # Assuming the maximum glyph value is known; adjust as needed
        self.env = env
        max_glyph = 5999 # Replace with the actual maximum glyph value
        self.observation_space = gym.spaces.Dict(
            {
                "glyphs": gym.spaces.Box(low=0, high=max_glyph, shape=env.observation_space["glyphs"].shape, dtype=np.int64),
                "glyphs_crop": gym.spaces.Box(low=0, high=max_glyph, shape=env.observation_space["glyphs_crop"].shape, dtype=np.int64)
            }
        )

    def step(self, *args, **kwargs):
        obs, reward, done, info = self.env.step(*args, **kwargs)
        return obs, reward, done, info

    def reset(self, *args, seed: int = None, **kwargs):
        return self.env.reset(*args, **kwargs)

class GlyphsCNNExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space: gym.spaces.Dict, args):
        super(GlyphsCNNExtractor, self).__init__(observation_space, features_dim=512)
        
        kwargs = dict()
        kwargs['network'] = dict()
        kwargs['network']['crop_dim'] = args.network_crop_dim
        kwargs['network']['char_edim'] = args.network_char_edim
        kwargs['network']['color_edim'] = args.network_color_edim
        kwargs['network']['glyph_edim'] = args.network_glyph_edim

        kwargs['network']['crop_inter_filters'] = args.network_crop_inter_filters
        kwargs['network']['crop_num_layers'] = args.network_crop_num_layers
        kwargs['network']['crop_out_filters'] = args.network_crop_out_filters
        kwargs['network']['crop_kernel_size'] = args.network_crop_kernel_size
        kwargs['network']['crop_stride'] = args.network_crop_stride
        kwargs['network']['crop_padding'] = args.network_crop_padding
        kwargs['network']['msg_hdim'] = args.network_msg_hdim
        kwargs['network']['blstats_hdim'] = args.network_blstats_hdim
        kwargs['network']['inv_edim'] = args.network_inv_edim
        kwargs['network']['inv_hdim'] = args.network_inv_hdim
        kwargs['network']['use_inventory'] = args.network_use_inventory
        kwargs['network']['add_char_color'] = args.network_add_char_color
        kwargs['network']['add_norm_after_linear'] = args.network_add_norm_after_linear
        kwargs['network']['fix_initialization'] = args.network_fix_initialization
        kwargs['network']['resnet_scale_channels'] = args.network_resnet_scale_channels
        kwargs['network']['resnet_num_layers'] = args.network_resnet_num_layers
        kwargs['network']['resnet_hdim'] = args.network_resnet_hdim
        kwargs['network']['obs_frame_stack'] = args.network_obs_frame_stack
        kwargs['network']['obs_kernel_size'] = args.network_obs_kernel_size
        kwargs['network']['resnet_num_blocks'] = args.network_resnet_num_blocks
        kwargs['network']['obs_conv_blocks'] = args.network_obs_conv_blocks
        kwargs['network']['hdim'] = args.network_hdim
        kwargs['network']['policy_num_fc_layers'] = args.network_policy_num_fc_layers
        kwargs['network']['resnet_num_fc_layers'] = args.network_resnet_num_fc_layers

        cfg = OmegaConf.create(kwargs)
        # transfer args to cfg
        self.mh_encoder = MiniHackEncoder(cfg)

    def forward(self, observations):
        x = self.mh_encoder(observations)
        return x

# Define the training environment
def make_env(env_name, horizon: int = 50):
    env = gym.make(env_name, observation_keys=("glyphs", "glyphs_crop",), max_episode_steps=horizon)
    env = GlyphsObservationWrapper(env)
    env = Monitor(env)
    return env

# Define the evaluation environment
def make_eval_env(env_name, horizon: int = 50):
    env = gym.make(env_name, observation_keys=("glyphs", "glyphs_crop",), max_episode_steps=horizon)
    env = GlyphsObservationWrapper(env)
    env = Monitor(env)
    return env

def main():
    # create argparser
    parser = argparse.ArgumentParser(description='Train a DQN agent on MiniHack')
    parser.add_argument('--total_time_steps', type=int, default=1_000_000, help='Total number of training steps')
    parser.add_argument('--learning_rate', type=float, default=0.0001, help='Learning rate for the optimizer')
    parser.add_argument('--buffer_size', type=int, default=100_000, help='Size of the replay buffer')
    parser.add_argument('--project', type=str, default='minihack', help='WandB project name')
    parser.add_argument('--entity', type=str, help='jtuyls', default=None)
    parser.add_argument('--env_name', type=str, default='MiniHack-Room-15x15-v0', help='Name of the environment')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size for training')
    parser.add_argument('--max_episode_steps', type=int, default=50, help='Maximum number of steps per episode')

    # MiniHack encoder
    parser.add_argument('--network_crop_dim', type=int, default=9)
    parser.add_argument('--network_char_edim', type=int, default=16)
    parser.add_argument('--network_color_edim', type=int, default=16)
    parser.add_argument('--network_glyph_edim', type=int, default=8)
    parser.add_argument('--network_crop_inter_filters', type=int, default=16)
    parser.add_argument('--network_crop_num_layers', type=int, default=5)
    parser.add_argument('--network_crop_out_filters', type=int, default=8)
    parser.add_argument('--network_crop_kernel_size', type=int, default=3)
    parser.add_argument('--network_crop_stride', type=int, default=1)
    parser.add_argument('--network_crop_padding', type=int, default=1)
    parser.add_argument('--network_msg_hdim', type=int, default=64)
    parser.add_argument('--network_blstats_hdim', type=int, default=512) # old: 512
    parser.add_argument('--network_inv_edim', type=int, default=32)
    parser.add_argument('--network_inv_hdim', type=int, default=256) # old: 256
    parser.add_argument('--network_use_inventory', type=int, default=1, choices=[0, 1])
    parser.add_argument('--network_add_char_color', type=int, default=1, choices=[0, 1])
    parser.add_argument('--network_add_norm_after_linear', type=int, default=1, choices=[0, 1])
    parser.add_argument('--network_fix_initialization', type=int, default=0, choices=[0, 1])
    parser.add_argument('--network_resnet_scale_channels', type=int, default=1)
    parser.add_argument('--network_resnet_hdim', type=int, default=512)
    parser.add_argument('--network_obs_frame_stack', type=int, default=1)
    parser.add_argument('--network_obs_kernel_size', type=int, default=3)
    parser.add_argument('--network_resnet_num_blocks', type=int, default=2) # old: 2
    parser.add_argument('--network_obs_conv_blocks', type=int, default=2) # old: 2
    parser.add_argument('--network_hdim', type=int, default=512)
    parser.add_argument('--network_policy_num_fc_layers', type=int, default=2) # old: 2
    parser.add_argument('--network_resnet_num_layers', type=int, default=2)
    parser.add_argument('--network_resnet_num_fc_layers', type=int, default=2) # old: 2

    args = parser.parse_args()

    # Setup WandB
    run = wandb.init(
        project=args.project,
        entity=args.entity,
        config={
            "learning_rate": args.learning_rate,
            "buffer_size": args.buffer_size,
            "gamma": 0.99,
            "tau": 1.0,
            "exploration_fraction": 0.1,
            "exploration_final_eps": 0.05,
            "exploration_initial_eps": 1.0,
            "max_grad_norm": 10,
            "env": args.env_name,
            "batch_size": args.batch_size,
            "total_time_steps": args.total_time_steps,
            "max_episode_steps": args.max_episode_steps
        },
        sync_tensorboard=True,
        name=f"scaled_dqn_sb3_{args.env_name}"
    )

    env = DummyVecEnv([partial(make_env, env_name=args.env_name, horizon=args.max_episode_steps)])
    eval_env = DummyVecEnv([partial(make_eval_env, env_name=args.env_name, horizon=args.max_episode_steps)])

    # Define the network architecture
    policy_kwargs = dict(
        features_extractor_class=GlyphsCNNExtractor,
        features_extractor_kwargs={"args": args},
    )

    # Initialize the DQN agent
    model = DQN(
        policy='CnnPolicy',
        env=env,
        learning_rate=args.learning_rate,  # Adjust as needed
        buffer_size=args.buffer_size,  # Size of the replay buffer
        learning_starts=1000,  # Number of steps before learning starts
        batch_size=args.batch_size,
        gamma=0.99,
        tau=1.0,  # For soft update of target parameters
        target_update_interval=1000,  # How often to update the target network
        train_freq=4,  # How often to train the model
        exploration_fraction=0.1,  # Fraction of total steps for exploration
        exploration_final_eps=0.05,  # Final value of random action probability
        exploration_initial_eps=1.0,  # Initial value of random action probability
        max_grad_norm=10,  # Gradient clipping
        verbose=1,
        policy_kwargs=policy_kwargs,
        tensorboard_log=f"logs/{run.id}",
        double_q=True,
    )

    # Define callbacks
    checkpoint_callback = CheckpointCallback(
        save_freq=100000,
        save_path='./models/',
        name_prefix='dqn_minihack'
    )
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path='./logs/best_model',
        log_path='./logs/results',
        eval_freq=50_000,
        n_eval_episodes=10,
        deterministic=True,
        render=False,
    )

    # Wandb callback for logging data to the WandB dashboard
    wandb_callback = WandbCallback(
        verbose=2
    )

    q_value_callback = LogQValuesCallback()

    callback = [checkpoint_callback, eval_callback, wandb_callback, q_value_callback]

    # Train the agent
    model.learn(
        total_timesteps=args.total_time_steps,
        callback=callback
    )
    # Save the model and VecNormalize statistics
    # model.save('dqn_minihack_final')
    # If using VecNormalize, uncomment the following line
    # env.save('vec_normalize.pkl')

if __name__ == '__main__':
    main()