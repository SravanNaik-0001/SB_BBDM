# model/fusion.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class MeanFusion(nn.Module):
    def forward(self, x):  # x: (B, V, C, H, W)
        return x.mean(dim=1)  # -> (B, C, H, W)

class MaxFusion(nn.Module):
    def forward(self, x):
        return x.max(dim=1)[0]

class Conv3DFusion(nn.Module):
    def __init__(self, in_channels, out_channels=None, kernel_size=3, padding=1):
        super().__init__()
        out_channels = out_channels or in_channels
        # treat views as depth dimension
        self.conv3d = nn.Conv3d(in_channels=in_channels, out_channels=out_channels,
                                kernel_size=(3,1,3), padding=(1,0,1))
        # after conv3d collapse view axis by mean
        self.project2d = nn.Conv2d(out_channels, out_channels, kernel_size=1)

    def forward(self, x):
        # x: (B, V, C, H, W) -> move to (B, C, V, H, W)
        x = x.permute(0,2,1,3,4)
        x = self.conv3d(x)        # (B, outC, V, H, W)
        x = x.mean(dim=2)         # collapse view -> (B, outC, H, W)
        return x

class ChannelAttentionFusion(nn.Module):
    def __init__(self, channels, hidden=64):
        super().__init__()
        # compute attention weights for each view per channel
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.ReLU(),
            nn.Linear(hidden, channels)
        )
    def forward(self, x):
        # x: (B, V, C, H, W)
        B, V, C, H, W = x.shape
        # global pool per view -> (B, V, C)
        gp = x.view(B, V, C, -1).mean(-1)  # (B, V, C)
        # compute attention per-channel across views
        # reshape to (B*V, C) -> produce scores then softmax across V
        scores = self.fc(gp.view(B*V, C)).view(B, V, C)  # (B, V, C)
        attn = torch.softmax(scores, dim=1)             # (B, V, C)
        attn = attn.view(B, V, C, 1, 1)
        fused = (x * attn).sum(dim=1)  # (B, C, H, W)
        return fused

class CrossAttentionFusion(nn.Module):
    def __init__(self, channels, embed_dim=256, n_heads=4):
        super().__init__()
        self.channels = channels
        self.embed = nn.Conv2d(channels, embed_dim, kernel_size=1)
        self.unembed = nn.Conv2d(embed_dim, channels, kernel_size=1)
        self.mha = nn.MultiheadAttention(embed_dim, n_heads, batch_first=True)

    def forward(self, x):
        # x: (B, V, C, H, W)
        B, V, C, H, W = x.shape
        # embed per-view features spatially -> (B, V, E, H, W)
        ef = self.embed(x.view(B*V, C, H, W))  # (B*V, E, H, W)
        ef = ef.view(B, V, -1, H*W).permute(0,1,3,2)  # (B, V, HW, E)
        # flatten views into sequence of length V and treat HW as tokens? We'll attend across views per pixel:
        # reshape to per-pixel sequence: (B*HW, V, E)
        ef = ef.permute(0,2,1,3).reshape(B*H*W, V, -1)
        out, _ = self.mha(ef, ef, ef)  # (B*H*W, V, E)
        # pool across V
        out = out.mean(dim=1)          # (B*H*W, E)
        out = out.view(B, H*W, -1).permute(0,2,1).view(B, -1, H, W)  # (B, E, H, W)
        out = self.unembed(out)  # back to (B, C, H, W)
        return out
