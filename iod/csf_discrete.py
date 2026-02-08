from typing import Dict, Any
import copy

import torch
import global_context
from garage import TrajectoryBatch
from garagei import log_performance_ex
from iod import sac_utils
from iod.dqn import DQN
import torch.nn.functional as F
import numpy as np
from garagei.experiment.option_local_runner import OptionLocalRunner

from iod.utils import record_video, get_torch_concat_obs, get_option_colors, FigManager, draw_2d_gaussians

class CSFDiscrete(DQN):
    def __init__(
            self,
            *args,
            log_sum_exp: bool = False,
            sample_new_z: bool = False,
            num_negative_z: int = 256,
            infonce_lam: float = 5.0,
            **kwargs,
    ):
        super().__init__(*args, **kwargs)

        self.infonce_lam = infonce_lam
        self.log_sum_exp = log_sum_exp
        self.num_negative_z = num_negative_z
        self.sample_new_z = sample_new_z

    def _get_train_trajectories_kwargs(self, runner: OptionLocalRunner) -> Dict:
        """Generate train trajectory arguments which are basically just the options (skills).

        Args:
            runner (OptionLocalRunner): the runner object

        Returns:
            Dict: dictionary containing the options
        """
        if self.discrete:
            extras = self._generate_option_extras(np.eye(self.dim_option)[np.random.randint(0, self.dim_option, runner._train_args.batch_size)])
        else:
            random_options = np.random.randn(runner._train_args.batch_size, self.dim_option)
            if self.unit_length:
                random_options /= np.linalg.norm(random_options, axis=-1, keepdims=True)
            extras = self._generate_option_extras(random_options)

        return dict(
            extras=extras,
            sampler_key='option_policy',
        )

    def _train_components(self, epoch_data):
        if self.replay_buffer is not None and self.replay_buffer.n_transitions_stored < self.min_buffer_size:
            return {}

        for _ in range(self._trans_optimization_epochs):
            train_store = {}

            if self.replay_buffer is None:
                mini_batch = self._get_mini_tensors(epoch_data)
            else:
                mini_batch = self._sample_replay_buffer()

            # Update trajectory encoder
            self._optimize_te(train_store, mini_batch)

            # Recompute the rewards since the trajectory encoder has changed
            self._update_rewards(train_store, mini_batch)

            # Update the policy
            self._optimize_op(train_store, mini_batch)

        sac_utils.update_targets(self)

        return train_store

    def _update_rewards(self, train_store: Dict, mini_batch: Dict) -> None:
        """Compute the rewards for the current mini batch using the learned representations.

        Args:
            train_store (Dict): training store
            mini_batch (Dict): mini batch data
        """
        obs = mini_batch['obs']
        next_obs = mini_batch['next_obs']

        cur_z = self.traj_encoder(obs).mean
        next_z = self.traj_encoder(next_obs).mean

        target_z = next_z - cur_z

        if self.log_sum_exp:
            if self.sample_new_z:
                new_z = torch.randn(self.num_negative_z, self.dim_option, device=mini_batch['options'].device)
                if self.unit_length:
                    new_z /= torch.norm(new_z, dim=-1, keepdim=True)
                pairwise_scores = target_z @ new_z.t()
            else:
                pairwise_scores = target_z @ mini_batch['options'].t()
            log_sum_exp = torch.logsumexp(pairwise_scores, dim=-1)

        if self.discrete:
            masks = (mini_batch['options'] - mini_batch['options'].mean(dim=1, keepdim=True)) * self.dim_option / (self.dim_option - 1 if self.dim_option != 1 else 1)
            rewards = (target_z * masks).sum(dim=1)
        else:
            inner = (target_z * mini_batch['options']).sum(dim=1)
            rewards = inner

        # For dual objectives
        mini_batch.update({
            'cur_z': cur_z,
            'next_z': next_z,
        })

        train_store.update({
            'PureRewardMean': rewards.mean(),
            'PureRewardStd': rewards.std(),
        })

        mini_batch['rewards'] = rewards
        if self.log_sum_exp:
            mini_batch['log_sum_exp'] = log_sum_exp

    def _optimize_te(self, train_store: Dict, mini_batch: Dict) -> None:
        """Optimizes the METRA representation loss, which consists of updating the trajectory encoder as well as performing dual gradient descent on lambda.

        Args:
            train_store (Dict): dictionary to store training losses
            mini_batch (Dict): dictionary containing the mini batch data
        """
        # Compute trajectory encoder loss
        self._update_loss_te(train_store, mini_batch)

        # Perform one step of gradient descent
        self._gradient_descent(
            train_store['LossTe'],
            optimizer_keys=(['traj_encoder']),
        )

    def _update_loss_te(self, train_store: Dict[str, Any], mini_batch: Dict[str, Any]) -> None:
        """Compute trajectory encoder loss.

        Args:
            train_store (Dict[str, Any]): training store
            mini_batch (Dict[str, Any]): mini batch data
        """
        # First compute the rewards for the current mini batch
        self._update_rewards(train_store, mini_batch)
        rewards = mini_batch['rewards']

        phi_x = mini_batch['cur_z']
        phi_y = mini_batch['next_z']

        if self.log_sum_exp:
            te_obj = rewards - self.infonce_lam * mini_batch['log_sum_exp']

        train_store.update({
            'phi_diff_l2': torch.square(phi_y - phi_x).sum(dim=1).mean(),
            'phi_l2': torch.square(phi_x).sum(dim=1).mean(),
        })

        loss_te = -te_obj.mean()

        train_store.update({
            'TeObjMean': te_obj.mean(),
            'LossTe': loss_te,
        })

    def _get_concat_obs(self, obs: torch.Tensor, option: torch.Tensor) -> torch.Tensor:
        """Straight call to the helper function get_torch_concat_obs.

        Args:
            obs (torch.Tensor): the observation tensor
            option (torch.Tensor): the option tensor

        Returns:
            torch.Tensor: concatenated observation tensor
        """
        return get_torch_concat_obs(obs, option)

    def _update_loss_qf(self, tensors, v):
        rewards = v['rewards'] * self._reward_scale_factor
        actions = v['actions']
        dones = v['dones']

        next_inputs = self._get_concat_obs(v['next_obs'], v['options'])
        inputs = self._get_concat_obs(v['obs'], v['next_options'])

        with torch.no_grad():
            if self.double_q:
                # Use online qf to get optimal actions
                selected_actions = torch.argmax(self.qf1(next_inputs), axis=1)
                # use target qf to get Q values for those actions
                selected_actions = selected_actions.long().unsqueeze(1)
                best_qvals = torch.gather(self.target_qf1(next_inputs),
                                          dim=1,
                                          index=selected_actions)
                best_qvals = best_qvals.squeeze(1)
            else:
                target_qvals_1 = self.target_qf1(next_inputs)
                best_qvals, _ = torch.max(target_qvals_1, dim=1)

        rewards_clipped = rewards
        if self._clip_reward is not None:
            rewards_clipped = torch.clamp(rewards, -1 * self._clip_reward,
                                          self._clip_reward)
        y_target = (rewards_clipped +
                    (1.0 - dones) * self.discount * best_qvals)
        y_target = y_target.unsqueeze(1)

        # optimize qf
        qvals = self.qf1(inputs)
        selected_qs = torch.gather(qvals, dim=1, index=actions.long().unsqueeze(1))
        qval_loss = F.smooth_l1_loss(selected_qs, y_target)

        tensors.update({
            'QTargetsMean': y_target.mean(),
            'QTdErrsMean': (selected_qs - y_target).mean(),
            'LossQf1': qval_loss,
        })

    def _evaluate_policy(self, runner, **kwargs):
        if self.discrete:
            eye_options = np.eye(self.dim_option)
            random_options = []
            colors = []
            for i in range(self.dim_option):
                num_trajs_per_option = self.num_random_trajectories // self.dim_option + (i < self.num_random_trajectories % self.dim_option)
                for _ in range(num_trajs_per_option):
                    random_options.append(eye_options[i])
                    colors.append(i)
            random_options = np.array(random_options)
            colors = np.array(colors)
            num_evals = len(random_options)
            from matplotlib import cm
            cmap = 'tab10' if self.dim_option <= 10 else 'tab20'
            random_option_colors = []
            for i in range(num_evals):
                random_option_colors.extend([cm.get_cmap(cmap)(colors[i])[:3]])
            random_option_colors = np.array(random_option_colors)
        else:
            random_options = np.random.randn(self.num_random_trajectories, self.dim_option)
            if self.unit_length:
                random_options = random_options / np.linalg.norm(random_options, axis=1, keepdims=True)
            random_option_colors = get_option_colors(random_options * 4)

        # Generate random trajectories based on random options
        random_trajectories = self._get_trajectories(
            runner,
            sampler_key='option_policy',
            extras=self._generate_option_extras(random_options),
            worker_update=dict(
                _render=False,
                _deterministic_policy=True,
            ),
            env_update=dict(_action_noise_std=None),
        )

        # with FigManager(runner, 'TrajPlot_RandomZ') as fm:
        #     runner._env.render_trajectories(
        #         random_trajectories, np.zeros((self.num_random_trajectories, 3)), self.eval_plot_axis, fm.ax
        #     )

        data = self.process_samples(random_trajectories)
        last_obs = torch.stack([torch.from_numpy(ob[-1]).to(self.device) for ob in data['obs']])
        
        option_dists = self.traj_encoder(last_obs)

        option_means = option_dists.mean.detach().cpu().numpy()
        option_stddevs = torch.ones_like(option_dists.stddev.detach().cpu()).numpy()
        option_samples = option_dists.mean.detach().cpu().numpy()

        option_colors = random_option_colors

        # Visualize last observation representation distribution
        with FigManager(runner, f'PhiPlot') as fm:
            draw_2d_gaussians(option_means, option_stddevs, option_colors, fm.ax)
            draw_2d_gaussians(
                option_samples,
                [[0.03, 0.03]] * len(option_samples),
                option_colors,
                fm.ax,
                fill=True,
                use_adaptive_axis=True,
            )

        if self.eval_record_video:
            if self.discrete:
                video_options = np.eye(self.dim_option)
                video_options = video_options.repeat(self.num_video_repeats, axis=0)
            else:
                if self.dim_option == 2:
                    radius = 1. if self.unit_length else 1.5
                    video_options = []
                    for angle in [3, 2, 1, 4]:
                        video_options.append([radius * np.cos(angle * np.pi / 4), radius * np.sin(angle * np.pi / 4)])
                    video_options.append([0, 0])
                    for angle in [0, 5, 6, 7]:
                        video_options.append([radius * np.cos(angle * np.pi / 4), radius * np.sin(angle * np.pi / 4)])
                    video_options = np.array(video_options)
                else:
                    video_options = np.random.randn(9, self.dim_option)
                    if self.unit_length:
                        video_options = video_options / np.linalg.norm(video_options, axis=1, keepdims=True)
                video_options = video_options.repeat(self.num_video_repeats, axis=0)

            video_trajectories = self._get_trajectories(
                runner,
                sampler_key='local_option_policy',
                extras=self._generate_option_extras(video_options),
                worker_update=dict(
                    _render=True,
                    _deterministic_policy=True,
                ),
            )
            record_video(runner, 'Video_RandomZ', video_trajectories, skip_frames=self.video_skip_frames)

        eval_option_metrics = {}

        with torch.no_grad():
            epoch_data = self._flatten_data(data)
            tensors = {}
            self._update_rewards(tensors, epoch_data)
            for key in tensors:
                eval_option_metrics[key] = tensors[key].item()

        # eval_option_metrics.update(runner._env.calc_eval_metrics(random_trajectories, is_option_trajectories=True))
        with global_context.GlobalContext({'phase': 'eval', 'policy': 'option'}):
            log_performance_ex(
                runner.step_itr,
                TrajectoryBatch.from_trajectory_list(self._env_spec, random_trajectories),
                discount=self.discount,
                additional_records=eval_option_metrics,
            )
        self._log_eval_metrics(runner)
