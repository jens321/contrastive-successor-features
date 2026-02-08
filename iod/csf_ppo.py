from typing import List, Dict, Any

import torch
from torch.nn import functional as F

import global_context
from garage import TrajectoryBatch
from garage.misc import tensor_utils
from garage.torch import compute_advantages, filter_valids
from garagei import log_performance_ex
from iod.iod import IOD
import numpy as np
from garagei.experiment.option_local_runner import OptionLocalRunner

from iod.utils import record_video, get_torch_concat_obs, get_option_colors, FigManager, draw_2d_gaussians


class CSF_PPO(IOD):
    def __init__(
            self,
            *,
            vf,
            gae_lambda,
            ppo_clip,
            infonce_lam: float = 1.0,
            num_negative_z: int = 256,
            **kwargs,
    ):
        super().__init__(**kwargs)

        self.vf = vf.to(self.device)
        self.param_modules.update(vf=self.vf)
        self.gae_lambda = gae_lambda
        self.ppo_clip = ppo_clip
        self.replay_buffer = None
        self.infonce_lam = infonce_lam
        self.num_negative_z = num_negative_z

    @property
    def policy(self):
        return {
            'option_policy': self.option_policy,
        }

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

    def _flatten_data(self, data):
        epoch_data = {}
        for key, value in data.items():
            epoch_data[key] = torch.tensor(np.concatenate(value, axis=0), dtype=torch.float32, device=self.device)
        return epoch_data

    def _get_concat_obs(self, obs: torch.Tensor, option: torch.Tensor) -> torch.Tensor:
        """Straight call to the helper function get_torch_concat_obs.

        Args:
            obs (torch.Tensor): the observation tensor
            option (torch.Tensor): the option tensor

        Returns:
            torch.Tensor: concatenated observation tensor
        """
        return get_torch_concat_obs(obs, option)

    @torch.no_grad()
    def _relabel(self, path_data: List[np.ndarray]) -> None:
        valids = [len(traj) for traj in path_data['obs']]

        obs_flat = torch.tensor(np.concatenate(path_data['obs'], axis=0), dtype=torch.float32, device=self.device)
        next_obs_flat = torch.tensor(np.concatenate(path_data['next_obs'], axis=0), dtype=torch.float32, device=self.device)
        options_flat = torch.tensor(np.concatenate(path_data['options'], axis=0), dtype=torch.float32, device=self.device)
        
        obs_with_option_flat = self._get_concat_obs(obs_flat, options_flat)
        # next_obs_with_option_flat = self._get_concat_obs(next_obs_flat, options_flat)

        cur_z = self.traj_encoder(obs_flat).mean
        next_z = self.traj_encoder(next_obs_flat).mean
        target_z = next_z - cur_z

        rewards = list((target_z * options_flat).sum(dim=1).cpu().split(valids, dim=0))
        path_data['rewards'] = rewards
        # relabel returns
        for i in range(len(path_data['returns'])):
            path_data['returns'][i] = tensor_utils.discount_cumsum(path_data['rewards'][i].cpu().numpy(), self.discount)

        v_input = self.option_policy.process_observations(obs_with_option_flat)
        v_pred = self.vf(v_input).flatten().cpu()
        v_pred = v_pred.split(valids, dim=0)
        v_pred = torch.nn.utils.rnn.pad_sequence(v_pred, batch_first=True, padding_value=0.0)

        rewards = torch.nn.utils.rnn.pad_sequence(
            path_data['rewards'],
            batch_first=True,
            padding_value=0.0
        )

        advantages = compute_advantages(self.discount, self.gae_lambda, self.max_path_length, v_pred, rewards.cpu())

        path_data['advantages'] = list(advantages.detach().cpu().numpy())

    def _update_loss_te(self, train_store: Dict[str, Any], mini_batch: Dict[str, Any]) -> None:
        """Compute trajectory encoder loss.

        Args:
            train_store (Dict[str, Any]): training store
            mini_batch (Dict[str, Any]): mini batch data
        """
        # First compute the rewards for the current mini batch
        cur_z = self.traj_encoder(mini_batch['obs']).mean
        next_z = self.traj_encoder(mini_batch['next_obs']).mean
        target_z = next_z - cur_z
        rewards = (target_z * mini_batch['options']).sum(dim=1)   

        phi_x = cur_z
        phi_y = next_z

        new_z = torch.randn(self.num_negative_z, self.dim_option, device=mini_batch['options'].device)
        if self.unit_length:
            new_z /= torch.norm(new_z, dim=-1, keepdim=True)
        pairwise_scores = target_z @ new_z.t()
        log_sum_exp = torch.logsumexp(pairwise_scores, dim=-1)

        te_obj = rewards - self.infonce_lam * log_sum_exp

        train_store.update({
            'phi_diff_l2': torch.square(phi_y - phi_x).sum(dim=1).mean(),
            'phi_l2': torch.square(phi_x).sum(dim=1).mean(),
        })

        loss_te = -te_obj.mean()

        train_store.update({
            'TeObjMean': te_obj.mean(),
            'LossTe': loss_te,
        })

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

    def _train_once_inner(self, path_data: List[np.ndarray]):
        
        self._relabel(path_data)
        epoch_data = self._flatten_data(path_data)

        for _ in range(self._trans_optimization_epochs):

            train_store = {}
            mini_batch = self._get_mini_tensors(epoch_data)

            # update trajectory encoder
            self._optimize_te(train_store, mini_batch)

            # relabel again
            self._relabel(path_data)
            epoch_data = self._flatten_data(path_data)

            loss_op_key = self._update_loss_op(train_store, mini_batch)
            self._gradient_descent(
                train_store[loss_op_key],
                optimizer_keys=['option_policy'],
                clip_gradient=True,
                model=self.option_policy,
            )

            loss_vf_key = self._update_loss_vf(train_store, mini_batch)
            self._gradient_descent(
                train_store[loss_vf_key],
                optimizer_keys=['vf'],
                clip_gradient=True,
                model=self.vf,
            )

        return train_store

    def _update_loss_vf(self, tensors, v):
        v_input = self._get_concat_obs(self.option_policy.process_observations(v['obs']), v['options'])
        v_pred = self.vf(v_input).flatten()

        v_target = v['returns']

        loss_vf = 0.5 * F.mse_loss(v_pred, v_target)

        tensors.update({
            'LossVf': loss_vf,
        })
        return 'LossVf'

    def _update_loss_op(self, tensors, v):
        obs_with_option_flat = self._get_concat_obs(v['obs'], v['options'])

        old_ll = v['log_probs']
        new_ll = self.option_policy(obs_with_option_flat)[0].log_prob(v['actions'])

        likelihood_ratio = (new_ll - old_ll).exp()

        advantages = v['advantages']
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # Calculate surrogate
        surrogate = likelihood_ratio * advantages

        # Clipping the constraint
        likelihood_ratio_clip = torch.clamp(likelihood_ratio, min=1 - self.ppo_clip, max=1 + self.ppo_clip)

        # Calculate surrotate clip
        surrogate_clip = likelihood_ratio_clip * advantages

        loss_op = -torch.min(surrogate, surrogate_clip)

        policy_entropies = self.option_policy(obs_with_option_flat)[0].entropy()
        loss_op = loss_op - self.alpha * policy_entropies

        loss_op = loss_op.mean()

        loss_key = 'LossSurrogateOp'
        tensors.update({
            loss_key: loss_op,
        })
        return loss_key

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

        with FigManager(runner, 'TrajPlot_RandomZ') as fm:
            runner._env.render_trajectories(
                random_trajectories, np.zeros((self.num_random_trajectories, 3)), self.eval_plot_axis, fm.ax
            )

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

        # with torch.no_grad():
        #     self._relabel(data)
        #     epoch_data = self._flatten_data(data)
        #     tensors = {}
        #     self._update_rewards(tensors, epoch_data)
        #     for key in tensors:
        #         eval_option_metrics[key] = tensors[key].item()

        # eval_option_metrics.update(runner._env.calc_eval_metrics(random_trajectories, is_option_trajectories=True))
        with global_context.GlobalContext({'phase': 'eval', 'policy': 'option'}):
            log_performance_ex(
                runner.step_itr,
                TrajectoryBatch.from_trajectory_list(self._env_spec, random_trajectories),
                discount=self.discount,
                additional_records=eval_option_metrics,
            )
        self._log_eval_metrics(runner)
