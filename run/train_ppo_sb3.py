import argparse
from functools import partial
import gym
import minihack
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
import torch.nn as nn
import numpy as np
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from gym.wrappers import TimeLimit
import wandb
from wandb.integration.sb3 import WandbCallback
from stable_baselines3.common.callbacks import BaseCallback

class GlyphsObservationWrapper(gym.ObservationWrapper):
    def __init__(self, env):
        super(GlyphsObservationWrapper, self).__init__(env)
        # Assuming the maximum glyph value is known; adjust as needed
        self.env = env
        max_glyph = 5999 # Replace with the actual maximum glyph value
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
    parser = argparse.ArgumentParser(description='Train a PPO agent on MiniHack')
    parser.add_argument('--total_time_steps', type=int, default=10_000_000, help='Total number of training steps')
    parser.add_argument('--learning_rate', type=float, default=0.0001, help='Learning rate for the optimizer')
    parser.add_argument('--n_steps', type=int, default=2048, help='The number of steps to run for each environment per update')
    parser.add_argument('--project', type=str, default='minihack', help='WandB project name')
    parser.add_argument('--entity', type=str, help='jtuyls', default=None)
    parser.add_argument('--env_name', type=str, default='MiniHack-Room-15x15-v0', help='Name of the environment')
    parser.add_argument('--batch_size', type=int, default=64, help='Batch size for training')
    parser.add_argument('--max_episode_steps', type=int, default=50, help='Maximum number of steps per episode')
    parser.add_argument('--ent_coef', type=float, default=0., help='Entropy coefficient for the loss calculation')
    parser.add_argument('--no-wandb', action="store_true", help="Disables env.render().")
    args = parser.parse_args()

    # Setup WandB
    run = wandb.init(
        project=args.project,
        entity=args.entity,
        config={
            "learning_rate": args.learning_rate,
            "n_steps": args.n_steps,
            "gamma": 0.99,
            "batch_size": args.batch_size,
            "env": args.env_name,
            "total_time_steps": args.total_time_steps,
            "max_episode_steps": args.max_episode_steps,
            "ent_coef": args.ent_coef
        },
        sync_tensorboard=True,
        name=f"ppo_sb3_{args.env_name}",
        mode="online" if not args.no_wandb else "disabled"
    )

    env = DummyVecEnv([partial(make_env, env_name=args.env_name, horizon=args.max_episode_steps)])
    eval_env = DummyVecEnv([partial(make_eval_env, env_name=args.env_name, horizon=args.max_episode_steps)])

    # Define the network architecture
    policy_kwargs = dict(
        features_extractor_class=GlyphsCNNExtractor,
        features_extractor_kwargs=dict(embedding_dim=32),
    )

    # Initialize the PPO agent
    model = PPO(
        policy='CnnPolicy',
        env=env,
        learning_rate=args.learning_rate,  # Adjust as needed
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        gamma=0.99,
        verbose=1,
        # policy_kwargs=policy_kwargs,
        tensorboard_log=f"logs/{run.id}",
        ent_coef=args.ent_coef
    )

    # Define callbacks
    checkpoint_callback = CheckpointCallback(
        save_freq=100000,
        save_path='./models/',
        name_prefix='ppo_minihack'
    )
    
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path='./logs/best_model',
        log_path='./logs/results',
        eval_freq=50_000,
        n_eval_episodes=10,
        deterministic=False,
        render=False,
    )

    # Wandb callback for logging data to the WandB dashboard
    wandb_callback = WandbCallback(
        verbose=2
    )

    callback = [checkpoint_callback, eval_callback, wandb_callback]

    # Train the agent
    model.learn(
        total_timesteps=args.total_time_steps,
        callback=callback
    )

    # Save the model and VecNormalize statistics
    # model.save('ppo_minihack_final')
    # If using VecNormalize, uncomment the following line
    # env.save('vec_normalize.pkl')

if __name__ == '__main__':
    main()