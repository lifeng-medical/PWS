import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class SEBlock(nn.Module):
    """Standard squeeze-and-excitation block."""

    def __init__(self, channels, reduction=16, min_hidden=4):
        super().__init__()
        hidden = max(channels // reduction, min_hidden)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        scale = self.avg_pool(x).view(b, c)
        scale = self.fc(scale).view(b, c, 1, 1)
        return x * scale


class CBAMChannelAttention(nn.Module):
    def __init__(self, channels, reduction=16, min_hidden=4):
        super().__init__()
        hidden = max(channels // reduction, min_hidden)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg = self.mlp(F.adaptive_avg_pool2d(x, 1))
        mx = self.mlp(F.adaptive_max_pool2d(x, 1))
        return self.sigmoid(avg + mx)


class CBAMSpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        assert kernel_size in (3, 7)
        padding = 3 if kernel_size == 7 else 1
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg = torch.mean(x, dim=1, keepdim=True)
        mx, _ = torch.max(x, dim=1, keepdim=True)
        return self.sigmoid(self.conv(torch.cat([avg, mx], dim=1)))


class CBAMBlock(nn.Module):
    """Convolutional block attention module."""

    def __init__(self, channels, reduction=16, spatial_kernel=7):
        super().__init__()
        self.channel_att = CBAMChannelAttention(channels, reduction=reduction)
        self.spatial_att = CBAMSpatialAttention(kernel_size=spatial_kernel)

    def forward(self, x):
        x = x * self.channel_att(x)
        x = x * self.spatial_att(x)
        return x


class ECABlock(nn.Module):
    """Efficient channel attention block."""

    def __init__(self, channels, gamma=2, b=1):
        super().__init__()
        kernel_size = int(abs((math.log2(channels) + b) / gamma))
        kernel_size = kernel_size if kernel_size % 2 else kernel_size + 1
        kernel_size = max(kernel_size, 3)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(
            1,
            1,
            kernel_size=kernel_size,
            padding=(kernel_size - 1) // 2,
            bias=False,
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        y = self.avg_pool(x)
        y = self.conv(y.squeeze(-1).transpose(-1, -2))
        y = self.sigmoid(y.transpose(-1, -2).unsqueeze(-1))
        return x * y


class LDSE(nn.Module):
    """
    Lesion-aware Dual-statistic Squeeze-and-Excitation
    适合皮肤病分类的改进通道注意力
    """
    def __init__(self, channels, reduction=16, min_hidden=32):
        super().__init__()
        hidden = max(channels // reduction, min_hidden)

        # 双统计压缩后的降维
        self.fc1 = nn.Sequential(nn.Linear(channels, hidden),
                                 nn.Linear(hidden, channels))
        self.fc2 = nn.Sequential(nn.Linear(channels, hidden),
                                 nn.Linear(hidden, channels))
        self.fc3 = nn.Sequential(nn.Linear(channels*2, hidden),
                                 nn.Linear(hidden, channels))

        # 双分支激励

        self.relu = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()

        # 可学习融合系数
        self.fuse = nn.Conv2d(channels*2, channels, kernel_size=1)

    def forward(self, x):
        b, c, _, _ = x.size()

        avg = F.adaptive_avg_pool2d(x, 1).view(b, c)   # [B, C]
        mx = F.adaptive_max_pool2d(x, 1).view(b, c)    # [B, C]



        avg = x * self.sigmoid(self.relu(self.fc1(avg))).unsqueeze(-1).unsqueeze(-1)
        mx = x * self.sigmoid(self.relu(self.fc2(mx))).unsqueeze(-1).unsqueeze(-1)
        #glo = x * self.sigmoid(self.relu(self.fc3(glo))).unsqueeze(-1).unsqueeze(-1)

        z = torch.cat([avg, mx], dim=1)                # [B, 2C]


        out = x + self.fuse(z)
        return out, z


class LBSA(nn.Module):
    """
    Lesion Boundary-aware Spatial Attention
    适合皮肤病分类的空间注意力
    """
    def __init__(self, kernel_size=7, use_directional_edge=True):
        super().__init__()
        assert kernel_size in (3, 7)
        padding = 3 if kernel_size == 7 else 1

        self.use_directional_edge = use_directional_edge

        if use_directional_edge:
            self.edge_h = nn.Conv2d(1, 1, kernel_size=(1, 3), padding=(0, 1), bias=False)
            self.edge_v = nn.Conv2d(1, 1, kernel_size=(3, 1), padding=(1, 0), bias=False)
        else:
            self.edge_conv = nn.Sequential(
                nn.Conv2d(1, 1, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(1),
                nn.ReLU(inplace=True)
            )

        self.fuse = nn.Conv2d(3, 1, kernel_size=kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_map = torch.mean(x, dim=1, keepdim=True)               # [B,1,H,W]
        max_map, _ = torch.max(x, dim=1, keepdim=True)             # [B,1,H,W]

        if self.use_directional_edge:
            edge_map = self.edge_h(avg_map) + self.edge_v(avg_map)
        else:
            edge_map = self.edge_conv(avg_map)

        spatial_map = torch.cat([avg_map, max_map, edge_map], dim=1)  # [B,3,H,W]
        attn = self.sigmoid(self.fuse(spatial_map))                   # [B,1,H,W]

        out = x + x * attn
        return out, attn


class DSCSA(nn.Module):
    """
    Dermoscopic SE-Channel and Spatial Attention Block
    先通道注意力，再空间注意力
    """
    def __init__(self, channels, reduction=16, spatial_kernel=7, use_directional_edge=True):
        super().__init__()
        self.channel_att = LDSE(channels, reduction=reduction)
        self.spatial_att = LBSA(
            kernel_size=spatial_kernel,
            use_directional_edge=use_directional_edge
        )

    def forward(self, x):
        x_c, ch_attn = self.channel_att(x)   # [B,C,H,W], [B,C,1,1]
        x_s, sp_attn = self.spatial_att(x) # [B,C,H,W], [B,1,H,W]

        x = x_c + x_s

        return x
        
class DermContrastiveLoss(nn.Module):
    """
    对皮肤病分类设计的对比学习损失：
    - Supervised Contrastive Loss
    - Prototype (center) Loss
    - Inter-class Margin Loss
    """

    def __init__(self, temperature=0.1, proto_weight=1.0, inter_weight=1.0, margin=1.0):
        super().__init__()
        self.T = temperature
        self.proto_w = proto_weight
        self.inter_w = inter_weight
        self.margin = margin

    def forward(self, features, labels):
        """
        features: (N, D) embedding (already normalized or not)
        labels: (N,)
        """

        device = features.device
        features = F.normalize(features, dim=1)

        N = features.size(0)

        # =========================
        # 1. Supervised Contrastive Loss
        # =========================
        sim = torch.matmul(features, features.T) / self.T  # (N,N)

        # mask self-contrast
        logits_mask = torch.ones_like(sim) - torch.eye(N, device=device)
        sim = sim * logits_mask

        labels = labels.view(-1, 1)
        pos_mask = torch.eq(labels, labels.T).float().to(device)
        pos_mask = pos_mask * logits_mask

        exp_sim = torch.exp(sim) * logits_mask

        log_prob = sim - torch.log(exp_sim.sum(dim=1, keepdim=True) + 1e-8)

        mean_log_prob_pos = (pos_mask * log_prob).sum(1) / (pos_mask.sum(1) + 1e-8)

        supcon_loss = -mean_log_prob_pos.mean()

        # =========================
        # 2. Class prototypes
        # =========================
        unique_labels = torch.unique(labels)

        proto_loss = 0.0
        prototypes = []

        for c in unique_labels:
            mask = (labels.squeeze() == c).squeeze()
            if mask.sum() == 0:
                continue
            proto = features[mask].mean(dim=0)
            prototypes.append(proto)

            proto_loss += ((features[mask] - proto) ** 2).mean()

        proto_loss = proto_loss / len(unique_labels)

        prototypes = torch.stack(prototypes, dim=0)

        # =========================
        # 3. Inter-class separation
        # =========================
        if prototypes.size(0) > 1:
            dist = torch.cdist(prototypes, prototypes, p=2)

            # mask diagonal
            eye = torch.eye(dist.size(0), device=device)
            dist = dist * (1 - eye)

            inter_loss = F.relu(self.margin - dist).pow(2).mean()
        else:
            inter_loss = torch.tensor(0.0, device=device)

        # =========================
        # total loss
        # =========================
        loss = self.proto_w * proto_loss + self.inter_w * inter_loss

        return loss
