import numpy as np
import torch

import global_context
from garage import TrajectoryBatch
from garagei import log_performance_ex
from iod import sac_utils
from iod.iod import IOD
import copy
import torch.nn.functional as F

from iod.utils import record_video

class DQN(IOD):
    def __init__(
            self,
            *,
            qf1,
            qf2,
            log_alpha,
            target_coef,
            tau,
            scale_reward,
            replay_buffer,
            min_buffer_size,
            pixel_shape=None,
            clip_rewards=None,
            double_q=True,
            **kwargs,
    ):
        super().__init__(**kwargs)

        self._clip_reward = clip_rewards

        self.qf1 = qf1.to(self.device)
        self.qf2 = qf2.to(self.device)

        self.target_qf1 = copy.deepcopy(self.qf1)
        self.target_qf2 = copy.deepcopy(self.qf2)

        self.double_q = double_q

        self.param_modules.update(
            qf1=self.qf1,
            qf2=self.qf2,
        )

        self.tau = tau

        self.replay_buffer = replay_buffer
        self.min_buffer_size = min_buffer_size

        self._reward_scale_factor = scale_reward

        self.pixel_shape = pixel_shape

    @property
    def policy(self):
        return {
            'option_policy': self.option_policy,
        }

    def _get_train_trajectories_kwargs(self, runner):
        extras = [{} for _ in range(runner._train_args.batch_size)]

        return dict(
            extras=extras,
            sampler_key='option_policy',
        )

    def _flatten_data(self, data):
        epoch_data = {}
        for key, value in data.items():
            epoch_data[key] = torch.tensor(np.concatenate(value, axis=0), dtype=torch.float32, device=self.device)
        return epoch_data

    def _update_replay_buffer(self, data):
        if self.replay_buffer is not None:
            # Add paths to the replay buffer
            for i in range(len(data['actions'])):
                path = {}
                for key in data.keys():
                    cur_list = data[key][i]
                    if cur_list.ndim == 1:
                        cur_list = cur_list[..., np.newaxis]
                    path[key] = cur_list
                self.replay_buffer.add_path(path)

    def _sample_replay_buffer(self):
        samples = self.replay_buffer.sample_transitions(self._trans_minibatch_size)
        data = {}
        for key, value in samples.items():
            if value.shape[1] == 1 and 'option' not in key:
                value = np.squeeze(value, axis=1)
            data[key] = torch.from_numpy(value).float().to(self.device)
        return data

    def _train_once_inner(self, path_data):
        self._update_replay_buffer(path_data)

        epoch_data = self._flatten_data(path_data)

        tensors = self._train_components(epoch_data)

        return tensors

    def _train_components(self, epoch_data):
        if self.replay_buffer is not None and self.replay_buffer.n_transitions_stored < self.min_buffer_size:
            return {}

        for _ in range(self._trans_optimization_epochs):
            tensors = {}

            if self.replay_buffer is None:
                v = self._get_mini_tensors(epoch_data)
            else:
                v = self._sample_replay_buffer()

            self._optimize_op(tensors, v)

        sac_utils.update_targets(self)
        print('EPSILON', self.option_policy._epsilon)

        return tensors

    def _optimize_op(self, tensors, internal_vars):
        self._update_loss_qf(tensors, internal_vars)

        self._gradient_descent(
            tensors['LossQf1'], #+ tensors['LossQf2'],
            optimizer_keys=['qf'],
            model=self.qf1,
            clip_gradient=True,
            clip_grad_val=10.0
        )

    def _update_loss_qf(self, tensors, v):
        rewards = v['rewards'] * self._reward_scale_factor
        actions = v['actions']
        dones = v['dones']

        next_inputs = v['next_obs']
        inputs = v['obs']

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
        random_trajectories = self._get_trajectories(
            runner,
            sampler_key='option_policy',
            extras=[{} for _ in range(self.num_random_trajectories)],
            worker_update=dict(
                _render=False,
                _deterministic_initial_state=False,
                _deterministic_policy=True, #NOTE: changed from original: self.eval_deterministic_traj,
            ),
            env_update=dict(_action_noise_std=None),
        )

        # with FigManager(runner, 'TrajPlot_RandomZ') as fm:
        #     runner._env.render_trajectories(
        #         random_trajectories, np.zeros((self.num_random_trajectories, 3)), self.eval_plot_axis, fm.ax
        #     )

        if self.eval_record_video:
            video_trajectories = self._get_trajectories(
                runner,
                sampler_key='local_option_policy',
                extras=[{} for _ in range(1)],
                worker_update=dict(
                    _render=True,
                    _deterministic_policy=True,
                ),
            )
            record_video(runner, 'Video_RandomZ', video_trajectories, skip_frames=self.video_skip_frames)

        eval_option_metrics = {}
        # eval_option_metrics.update(runner._env.calc_eval_metrics(random_trajectories, is_option_trajectories=True))
        with global_context.GlobalContext({'phase': 'eval', 'policy': 'option'}):
            log_performance_ex(
                runner.step_itr,
                TrajectoryBatch.from_trajectory_list(self._env_spec, random_trajectories),
                discount=self.discount,
                additional_records=eval_option_metrics,
            )
        self._log_eval_metrics(runner)
