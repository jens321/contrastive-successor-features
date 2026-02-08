import argparse
from functools import partial

import gym
import minihack
import torch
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
                    q_values = self.model.q_net(torch.from_numpy(observations).to('cuda')).cpu().numpy()
                    max_q_value = q_values.max()

                # Log Q values to wandb
                wandb.log({"max_q_value": max_q_value, "min_q_value": q_values.min(), "mean_q_value": q_values.mean()})

        return True

class GlyphsObservationWrapper(gym.ObservationWrapper):
    def __init__(self, env):
        super(GlyphsObservationWrapper, self).__init__(env)
        # Assuming the maximum glyph value is known; adjust as needed
        self.env = env
        max_glyph = 5999  # Replace with the actual maximum glyph value
        self.observation_space = gym.spaces.Box(
            low=0,
            high=max_glyph,
            shape=self.env.observation_space['glyphs'].shape,
            dtype=np.int32
        )

    def step(self, *args, **kwargs):
        obs, reward, done, info = self.env.step(*args, **kwargs)
        return obs['glyphs'], reward, done, info

    def reset(self, *args, seed: int = None, **kwargs):
        return self.env.reset(*args, **kwargs)['glyphs']

class GlyphsCNNExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space: gym.spaces.Box, embedding_dim=16):
        super(GlyphsCNNExtractor, self).__init__(observation_space, features_dim=512)
        num_glyphs = int(observation_space.high.max() + 1)
        self.embedding = nn.Embedding(num_embeddings=num_glyphs, embedding_dim=embedding_dim)
        self.cnn = nn.Sequential(
            nn.Conv2d(embedding_dim, 32, kernel_size=4, stride=2, padding=1),
            # nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            # nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=4, stride=2, padding=1),
            # nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Flatten(),
        )

        with torch.no_grad():
            sample_input = torch.zeros((1, *observation_space.shape), dtype=torch.long)
            sample_embedding = self.embedding(sample_input).permute(0, 3, 1, 2)
            n_flatten = self.cnn(sample_embedding).shape[1]

        self.linear = nn.Sequential(
            nn.Linear(n_flatten, 512),
            # nn.LayerNorm(512),
            nn.ReLU()
        )
        self._features_dim = 512

    def forward(self, observations):
        x = observations.long()
        x = self.embedding(x)
        x = x.permute(0, 3, 1, 2)
        x = self.cnn(x)
        x = self.linear(x)

        return x

# Define the training environment
def make_env(env_name, horizon: int = 50):
    env = gym.make(env_name, observation_keys=("glyphs",), max_episode_steps=horizon)
    env = GlyphsObservationWrapper(env)
    env = Monitor(env)
    return env

# Define the evaluation environment
def make_eval_env(env_name, horizon: int = 50):
    env = gym.make(env_name, observation_keys=("glyphs",), max_episode_steps=horizon)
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
        name=f"dqn_sb3_{args.env_name}"
    )

    env = DummyVecEnv([partial(make_env, env_name=args.env_name, horizon=args.max_episode_steps)])
    eval_env = DummyVecEnv([partial(make_eval_env, env_name=args.env_name, horizon=args.max_episode_steps)])

    # Define the network architecture
    policy_kwargs = dict(
        features_extractor_class=GlyphsCNNExtractor,
        features_extractor_kwargs=dict(embedding_dim=32),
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