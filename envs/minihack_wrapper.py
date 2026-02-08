
import gym
from nle.env.base import NLE
from minihack.tiles.glyph_mapper import GlyphMapper

class MiniHackWrapper(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)

        self._glyph_mapper = GlyphMapper()

    def step(self, action, render: bool = False):
        obs, reward, done, info = self.env.step(action)
        # print(done)

        if render:
            info['render'] = self._glyph_mapper.to_rgb(obs["glyphs_crop"]).transpose(2, 0, 1)

        # correct done signal
        # if done:
        #     print(info)
        #     done = info["end_status"] != NLE.StepStatus.ABORTED
        #     print(done)
        # NOTE: seems like MiniHack actually sets done signal correctly

        return obs, reward, done, info
