import numpy as np

import torch
from torch import nn
import torch.nn.functional as F
from nle.nethack.nethack import TERMINAL_SHAPE

from garagei.torch.modules.spectral_norm import spectral_norm
from garagei.torch.modules.crop_net import Crop
from garagei.torch.modules.topline_net import TopLineEncoder
from garagei.torch.modules.bottomline_net import BottomLineEncoder
from garagei.torch.modules.inv_net import InventoryNet
from garagei.torch.modules.resnet import CharColorEncoderResnet
from garagei.torch.modules.modality_mixer import ModalityMixer


class NormLayer(nn.Module):
    def __init__(self, name, dim=None):
        super().__init__()
        if name == 'none':
            self._layer = None
        elif name == 'layer':
            assert dim != None
            self._layer = nn.LayerNorm(dim)
        else:
            raise NotImplementedError(name)

    def forward(self, features):
        if self._layer is None:
            return features
        return self._layer(features)


class CNN(nn.Module):
    def __init__(self, num_inputs, act=nn.ELU, norm='none', cnn_depth=48, cnn_kernels=(4, 4, 4, 4), mlp_layers=(400, 400, 400, 400), spectral_normalization=False):
        super().__init__()

        self._num_inputs = num_inputs
        self._act = act()
        self._norm = norm
        self._cnn_depth = cnn_depth
        self._cnn_kernels = cnn_kernels
        self._mlp_layers = mlp_layers

        self._conv_model = []
        for i, kernel in enumerate(self._cnn_kernels):
            if i == 0:
                prev_depth = num_inputs
            else:
                prev_depth = 2 ** (i - 1) * self._cnn_depth
            depth = 2 ** i * self._cnn_depth
            if spectral_normalization:
                self._conv_model.append(spectral_norm(nn.Conv2d(prev_depth, depth, kernel, stride=2)))
            else:
                self._conv_model.append(nn.Conv2d(prev_depth, depth, kernel, stride=2))
            self._conv_model.append(NormLayer(norm, depth))
            self._conv_model.append(self._act)
        self._conv_model = nn.Sequential(*self._conv_model)

    def forward(self, data):
        output = self._conv_model(data)
        output = output.reshape(output.shape[0], -1)
        return output


class Encoder(nn.Module):
    def __init__(
            self,
            pixel_shape,
            spectral_normalization=False,
            cnn_kernels=(4,4,4,4)
    ):
        super().__init__()

        self.pixel_shape = pixel_shape
        self.pixel_dim = np.prod(pixel_shape)

        self.pixel_depth = self.pixel_shape[-1]

        self.encoder = CNN(self.pixel_depth, spectral_normalization=spectral_normalization, cnn_kernels=cnn_kernels)

    def forward(self, input):
        assert len(input.shape) == 2

        pixel = input[..., :self.pixel_dim].reshape(-1, *self.pixel_shape).permute(0, 3, 1, 2)
        state = input[..., self.pixel_dim:]

        pixel = pixel / 255.

        rep = self.encoder(pixel)
        rep = rep.reshape(rep.shape[0], -1)
        output = torch.cat([rep, state], dim=-1)

        return output


class WithEncoder(nn.Module):
    def __init__(
            self,
            encoder,
            module,
    ):
        super().__init__()

        self.encoder = encoder
        self.module = module

    def get_rep(self, input):
        return self.encoder(input)

    def forward(self, *inputs):
        rep = self.get_rep(inputs[0])
        return self.module(rep, *inputs[1:])

    def forward_mode(self, *inputs):
        rep = self.get_rep(inputs[0])
        return self.module.forward_mode(rep, *inputs[1:])
    

def interleave(*args):
    return [val for pair in zip(*args) for val in pair]

def selectt(embedding_layer, x, use_index_select):
    """Use index select instead of default forward to possible speed up embedding."""
    if use_index_select:
        out = embedding_layer.weight.index_select(0, x.view(-1))
        # handle reshaping x to 1-d and output back to N-d
        return out.view(x.shape + (-1,))
    else:
        return embedding_layer(x)

class MiniHackEncoder(nn.Module):
    """
    """
    def __init__(self, cfg, observation_space = None, preprocess_obs_in_forward: bool = False):
        super(MiniHackEncoder, self).__init__()
        self.cfg = cfg
        self.obs_shape = TERMINAL_SHAPE

        self.observation_space = observation_space
        self.preprocess_obs_in_forward = preprocess_obs_in_forward

        # Register buffers
        self.register_buffer("reward_sum", torch.zeros(()))
        self.register_buffer("reward_m2", torch.zeros(()))
        self.register_buffer("reward_count", torch.zeros(()).fill_(1e-8))
    
        self.crop = Crop(self.obs_shape[0] - 3, self.obs_shape[1], self.cfg.network.crop_dim, self.cfg.network.crop_dim)
        crop_in_channels = [self.cfg.network.glyph_edim] + [self.cfg.network.crop_inter_filters] * (self.cfg.network.crop_num_layers - 1)
        crop_out_channels = [self.cfg.network.crop_inter_filters] * (self.cfg.network.crop_num_layers - 1) + [self.cfg.network.crop_out_filters]
        conv_extract_crop = []
        norm_extract_crop = []
        for i in range(self.cfg.network.crop_num_layers):
            conv_extract_crop.append(nn.Conv2d(
                in_channels=crop_in_channels[i],
                out_channels=crop_out_channels[i],
                kernel_size=(self.cfg.network.crop_kernel_size, self.cfg.network.crop_kernel_size),
                stride=self.cfg.network.crop_stride,
                padding=self.cfg.network.crop_padding,
            ))
            norm_extract_crop.append(nn.BatchNorm2d(crop_out_channels[i]))
        self.extract_crop_representation = nn.Sequential(
            *interleave(conv_extract_crop, norm_extract_crop, [nn.ELU()] * len(conv_extract_crop))
        )
        self.crop_out_dim = self.cfg.network.crop_dim ** 2 * self.cfg.network.crop_out_filters

        # Top and bottomline encoders
        # self.topline_encoder = TopLineEncoder(cfg, msg_hdim=self.cfg.network.msg_hdim)
        # self.bottomline_encoder = BottomLineEncoder(cfg, hdim=self.cfg.network.blstats_hdim//4)

        # Inventory encoders
        # if self.cfg.network.use_inventory:
        #     self.inventory_encoder = InventoryNet(inv_edim=self.cfg.network.inv_edim, inv_hdim=self.cfg.network.inv_hdim)

        # Register main observation encoder
        obs_shape = (self.obs_shape[0] - 3, self.obs_shape[1])
        self.obs_encoder = CharColorEncoderResnet(obs_shape, self.cfg)

        self.out_dim = sum(
            [
                # self.topline_encoder.msg_hdim,
                # self.bottomline_encoder.hdim,
                self.obs_encoder.hdim,
                self.crop_out_dim,
                # self.inventory_encoder.inv_hdim if self.cfg.network.use_inventory else 0
            ]
        )

        self.modality_mixer = ModalityMixer(cfg, self.out_dim)

        embedding_dim = 16
        num_glyphs = int(5999 + 1)

        self.embedding = nn.Embedding(num_embeddings=num_glyphs, embedding_dim=embedding_dim)

        if self.preprocess_obs_in_forward:
            self.observation_dim = sum([np.prod(v.shape) for v in self.observation_space.spaces.values()])

    def forward(self, x):
        B, _ = x.shape
        if self.preprocess_obs_in_forward:
            env_outputs = dict()
            idx = 0
            for k, v in self.observation_space.spaces.items():
                env_outputs[k] = x[:, idx:idx + np.prod(v.shape)].reshape(B, *v.shape)
                idx += np.prod(v.shape)

            env_outputs['option'] = x[:, idx:]
        else:
            env_outputs = x

        B, H, W = env_outputs["glyphs"].shape

        # # Encode blstats 
        # bottom_line = env_outputs["tty_chars"][:, -2:, :].contiguous()
        # blstats_rep = self.bottomline_encoder(
        #     bottom_line.float(memory_format=torch.contiguous_format).view(B, -1)
        # ) 

        # # Encode topline
        # topline = env_outputs["tty_chars"][:, 0, :].contiguous()
        # topline_rep = self.topline_encoder(
        #     topline.float(memory_format=torch.contiguous_format).view(B, -1)
        # )

        # st = [topline_rep, blstats_rep]

        # # Encode inventory if using
        # if self.cfg.network.use_inventory:
        #     inv_rep = self.inventory_encoder(
        #         env_outputs["inv_glyphs"].contiguous().int().view(B, -1), 
        #     )

        #     st.append(inv_rep)

        # Encode main observation
        st = []
        # tty_chars = env_outputs["tty_chars"][:, 1:-2, :].contiguous().float(memory_format=torch.contiguous_format).view(B, H - 3, W)
        # tty_colors = env_outputs["tty_colors"][:, 1:-2, :].contiguous().view(B, H - 3, W)
        glyphs = env_outputs["glyphs"].contiguous().view(B, H, W)

        # tty_cursor = env_outputs["tty_cursor"].contiguous().view(B, -1)
        # st.append(self.obs_encoder(tty_chars, tty_colors))
        st.append(self.obs_encoder(glyphs))

        # Encode crop 
        # tty_cursor = tty_cursor.clone() # very important! otherwise we'll mess with tty_cursor below

        # tty_cursor[:, 0] -= 1 # adjust y position for cropping below

        # tty_cursor = tty_cursor.flip(-1) # flip (y, x) to be (x, y)
        # crop_tty_chars = self.crop(tty_chars[..., :, :], tty_cursor)
        # crop_tty_colors = self.crop(tty_colors[..., :, :], tty_cursor)
        crop_glyphs = env_outputs["glyphs_crop"]

        # crop_chars = selectt(self.obs_encoder.char_embeddings, crop_tty_chars.long(), True)
        # crop_colors = selectt(self.obs_encoder.color_embeddings, crop_tty_colors.long(), True)
        crop_glyphs = selectt(self.obs_encoder.glyph_embeddings, crop_glyphs.long(), True)

        # if self.cfg.network.add_char_color:
        #     crop_obs = crop_chars + crop_colors
        # else:
        #     crop_obs = torch.cat([crop_chars, crop_colors], dim=-1)
        # st.append(
        #     self.extract_crop_representation(crop_obs.permute(0, 3, 1, 2).contiguous()).view(B, -1)
        # )

        st.append(self.extract_crop_representation(crop_glyphs.permute(0, 3, 1, 2).contiguous()).view(B, -1))

        st = torch.cat(st, dim=1)
        st = self.modality_mixer(st)

        if 'option' in env_outputs:
            st = torch.cat([st, env_outputs['option']], dim=-1)

        return st

    @torch.no_grad()
    def update_running_moments(self, reward_batch):
        """Maintains a running mean of reward."""
        new_count = len(reward_batch)
        new_sum = torch.sum(reward_batch)
        new_mean = new_sum / new_count

        curr_mean = self.reward_sum / self.reward_count
        new_m2 = torch.sum((reward_batch - new_mean) ** 2) + (
            (self.reward_count * new_count)
            / (self.reward_count + new_count)
            * (new_mean - curr_mean) ** 2
        )

        self.reward_count += new_count
        self.reward_sum += new_sum
        self.reward_m2 += new_m2

    @torch.no_grad()
    def get_running_std(self):
        """Returns standard deviation of the running mean of the reward."""
        return torch.sqrt(self.reward_m2 / self.reward_count)

    def _select(self, embed, x):
        # Work around slow backward pass of nn.Embedding, see
        # https://github.com/pytorch/pytorch/issues/24912
        out = embed.weight.index_select(0, x.reshape(-1))
        return out.reshape(x.shape + (-1,))

    def _embed_actions(self, lagged_actions, T, B):
        lags = lagged_actions.view(T * B, -1).long()
        action_emb = []

        for i in range(lags.shape[1]):
            action_emb.append(self._select(self.action_embed,
                                  lags[:, i]))

        # -- [B x W x H x K]
        action_rep = torch.cat(action_emb, dim=-1)#self.extract_action_representation(action_emb)
        action_rep = action_rep.view(T * B, -1)
        return action_rep

    @torch.no_grad()
    def update_running_moments(self, reward_batch):
        """Maintains a running mean of reward."""
        new_count = len(reward_batch)
        new_sum = torch.sum(reward_batch)
        new_mean = new_sum / new_count

        curr_mean = self.reward_sum / self.reward_count
        new_m2 = torch.sum((reward_batch - new_mean) ** 2) + (
            (self.reward_count * new_count)
            / (self.reward_count + new_count)
            * (new_mean - curr_mean) ** 2
        )

        self.reward_count += new_count
        self.reward_sum += new_sum
        self.reward_m2 += new_m2

    @torch.no_grad()
    def get_running_std(self):
        """Returns standard deviation of the running mean of the reward."""
        return torch.sqrt(self.reward_m2 / self.reward_count)
        
