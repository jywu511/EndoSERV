from functools import partial
import torch
from torch import nn
import torch.nn.functional as F
from .models import read_weights, resize


def window(hits, n, width):
    if not 0 < width <= n:
        raise ValueError(f"Cannot retrieve {width} from {n}")
    scores = torch.bincount(hits.cpu(), minlength=n)
    if len(scores) != n:
        raise ValueError("Invalid gallery index")
    sums = scores.unfold(0, width, 1).sum(-1)
    start = int(sums.argmax())
    return list(range(start, start + width))


def around(index, n, width):
    if not 0 <= index < n or width > n:
        raise ValueError("Invalid reference or window size")
    start = min(n - width, max(index - width // 2, 0))
    return list(range(start, start + width))


class GlobalBranch(nn.Module):
    """Frozen R2Former global descriptor."""

    def __init__(self, path):
        super().__init__()
        from timm.models.vision_transformer import Block, PatchEmbed

        self.patch_embed = PatchEmbed(img_size=(480, 640), patch_size=16, in_chans=3, embed_dim=384)
        self.cls_token = nn.Parameter(torch.empty(1, 1, 384))
        self.dist_token = nn.Parameter(torch.empty(1, 1, 384))
        self.pos_embed = nn.Parameter(torch.empty(1, 1202, 384))
        norm = partial(nn.LayerNorm, eps=1e-6)
        self.blocks = nn.Sequential(
            *[
                Block(dim=384, num_heads=6, mlp_ratio=4, qkv_bias=True, norm_layer=norm)
                for _ in range(12)
            ]
        )
        self.norm = norm(384)
        self.head = nn.Linear(384, 256)
        self.head_dist = nn.Linear(384, 256)
        self.load_state_dict(read_weights(path), strict=True)
        self.eval().requires_grad_(False)

    def forward(self, x):
        x = resize(x, (480, 640))
        x = (x - x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]) / x.new_tensor(
            [0.229, 0.224, 0.225]
        )[None, :, None, None]
        tokens = torch.cat((self.cls_token, self.dist_token), 1).expand(len(x), -1, -1)
        z = self.norm(self.blocks(torch.cat([tokens, self.patch_embed(x)], 1) + self.pos_embed))
        return F.normalize((self.head(z[:, 0]) + self.head_dist(z[:, 1])) * 0.5, dim=1)


class Retriever:
    def __init__(self, cfg, gallery):
        self.device = cfg.device
        self.net = GlobalBranch(cfg.retrieval).to(self.device)
        self.database = self.encode(gallery)

    @torch.no_grad()
    def encode(self, frames):
        out = []
        for i in range(0, len(frames), 4):
            x = torch.stack([frames[j].image for j in range(i, min(i + 4, len(frames)))])
            out.append(self.net(x.to(self.device)).cpu())
        return torch.cat(out)

    def scores(self, frames):
        return self.encode(frames) @ self.database.T

    def retrieve(self, frames, width):
        return window(self.scores(frames).argmax(1), len(self.database), width)

    def candidates(self, frames, n=10):
        scores = self.scores(frames)
        hits = torch.bincount(scores.argmax(1), minlength=len(self.database))
        return (hits.float() + scores.mean(0) * 0.25).argsort(descending=True)[:n].tolist()
