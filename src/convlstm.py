"""Spatio-temporal deep model: a ConvLSTM reads the last four years of loss, climate, MODIS and GRACE fields
together with static site layers, and predicts the loss fraction of every 500 m cell in the next year."""
import torch
import torch.nn as nn


class ConvLSTMCell(nn.Module):
    def __init__(self, cin, hidden, k=3):
        super().__init__()
        self.hidden = hidden
        self.conv = nn.Conv2d(cin + hidden, 4 * hidden, k, padding=k // 2)

    def forward(self, x, h, c):
        i, f, o, g = torch.chunk(self.conv(torch.cat([x, h], 1)), 4, 1)
        c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
        h = torch.sigmoid(o) * torch.tanh(c)
        return h, c


class ForestConvLSTM(nn.Module):
    def __init__(self, c_dyn, c_static, hidden=32):
        super().__init__()
        self.enc = nn.Sequential(nn.Conv2d(c_dyn + c_static, hidden, 3, padding=1), nn.GELU())
        self.cell1 = ConvLSTMCell(hidden, hidden, 3)
        self.cell2 = ConvLSTMCell(hidden, hidden, 5)          # wider receptive field for spread
        self.head = nn.Sequential(nn.Conv2d(hidden + c_static, hidden, 3, padding=1), nn.GELU(),
                                  nn.Conv2d(hidden, 1, 1))
        # linear skip from the most recent year's fields: the network starts as a logistic model on last year's
        # loss, climate and site layers, and the ConvLSTM only has to learn what that misses
        self.skip = nn.Conv2d(c_dyn + c_static, 1, 1)
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        nn.init.zeros_(self.skip.weight)
        nn.init.constant_(self.skip.bias, -4.6)               # logit(0.01), close to the mean annual loss

    def forward(self, dyn, static):
        """dyn: (B, T, C_dyn, H, W), static: (B, C_static, H, W) -> logits (B, H, W)"""
        B, T, _, H, W = dyn.shape
        h1 = c1 = h2 = c2 = dyn.new_zeros(B, self.cell1.hidden, H, W)
        for t in range(T):
            x = self.enc(torch.cat([dyn[:, t], static], 1))
            h1, c1 = self.cell1(x, h1, c1)
            h2, c2 = self.cell2(h1, h2, c2)
        out = self.head(torch.cat([h2, static], 1)) + self.skip(torch.cat([dyn[:, -1], static], 1))
        return out.squeeze(1)
