
from nle import nethack
from nle.nethack import INV_SIZE
import torch
from torch import nn

def selectt(embedding_layer, x, use_index_select):
    """Use index select instead of default forward to possible speed up embedding."""
    if use_index_select:
        out = embedding_layer.weight.index_select(0, x.view(-1))
        # handle reshaping x to 1-d and output back to N-d
        return out.view(x.shape + (-1,))
    else:
        return embedding_layer(x)

class InventoryNet(nn.Module):
    """
    Encodes the inventory strings.
    """
    def __init__(self, inv_edim: int, inv_hdim: int):
        super(InventoryNet, self).__init__()
        
        self.inv_edim = inv_edim
        self.inv_hdim = inv_hdim

        self.emb = nn.Embedding(nethack.MAX_GLYPH + 1, self.inv_edim)
        self.mlp = nn.Sequential(
            nn.Linear(INV_SIZE[0] * self.inv_edim, self.inv_hdim),
            nn.LayerNorm(self.inv_hdim),
            nn.ELU(),
            nn.Linear(self.inv_hdim, self.inv_hdim)
        )

    def forward(self, inv_glyphs: torch.Tensor):
        B = inv_glyphs.shape[0]
        inv_emb = selectt(self.emb, inv_glyphs, True)
        inv_emb = inv_emb.view(B, INV_SIZE[0] * self.inv_edim)
        inv_rep = self.mlp(inv_emb)

        return inv_rep
        