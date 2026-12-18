import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

import config as C


def conv1x1_bn(in_ch, out_ch):
    return nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, bias=False), nn.BatchNorm2d(out_ch))


class SelfGate(nn.Module):

    def __init__(self, ch, gate_dim):
        super().__init__()
        self.h_conv = nn.Sequential(
            nn.Conv2d(ch, gate_dim, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(gate_dim, ch, 1),
        )

    def forward(self, s):
        return torch.sigmoid(self.h_conv(s)) * s


class GFEM(nn.Module):
    def __init__(self, deep_ch, shallow_ch, hidden=128, gate_dim=64, outer_sigmoid=False, dropout=0.2):
        super().__init__()
        self.proj1 = conv1x1_bn(deep_ch, hidden)
        self.proj2 = conv1x1_bn(shallow_ch, hidden)
        self.gate1 = SelfGate(hidden, gate_dim)
        self.gate2 = SelfGate(hidden, gate_dim)
        self.fuse = conv1x1_bn(hidden, deep_ch)
        self.outer_sigmoid = outer_sigmoid
        self.drop = nn.Dropout2d(dropout)

    def forward(self, s1, s2):
        s1_up = F.interpolate(self.proj1(s1), size=s2.shape[-2:], mode="bilinear", align_corners=False)
        s1_g = self.gate1(s1_up)
        if self.outer_sigmoid:
            s1_g = torch.sigmoid(s1_g)

        s2_g = self.gate2(self.proj2(s2))

        s_p = s1_g * s2_g

        s_p = F.adaptive_avg_pool2d(s_p, s1.shape[-2:])
        s_k = s1 + self.fuse(s_p)
        return self.drop(s_k)


class AttentionPooling(nn.Module):

    def __init__(self, in_ch, heads=4, hidden=256, dropout=0.2):
        super().__init__()
        self.score = nn.Conv2d(in_ch, heads, 1)
        self.proj = nn.Sequential(
            nn.Linear(heads * in_ch, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        feats = x.flatten(2)
        attn = self.score(x).flatten(2).softmax(dim=-1)
        pooled = torch.einsum("bhn,bcn->bhc", attn, feats)
        return self.proj(pooled.flatten(1))


class GAPHead(nn.Module):

    def __init__(self, in_ch, hidden=256, dropout=0.2):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(in_ch, hidden), nn.GELU(), nn.Dropout(dropout))

    def forward(self, x):
        return self.proj(x.mean(dim=(2, 3)))


class GatedLinearClassifier(nn.Module):

    def __init__(self, hidden, num_classes, dropout=0.2):
        super().__init__()
        self.w1 = nn.Linear(hidden, hidden)
        self.w2 = nn.Linear(hidden, hidden)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hidden, num_classes)

    def forward(self, x):
        x = F.gelu(self.w1(x)) * torch.sigmoid(self.w2(x))
        return self.out(self.drop(x))


def default_model_cfg():
    return {
        "backbone": C.BACKBONE,
        "pretrained": C.PRETRAINED,
        "num_classes": len(C.CLASSES),
        "use_gfem": C.USE_GFEM,
        "use_attn_pool": C.USE_ATTN_POOL,
        "use_glu": C.USE_GLU,
        "gfem_hidden": C.GFEM_HIDDEN,
        "gfem_gate_dim": C.GFEM_GATE_DIM,
        "gfem_outer_sigmoid": C.GFEM_OUTER_SIGMOID,
        "gfem_dropout": C.GFEM_DROPOUT,
        "attn_heads": C.ATTN_HEADS,
        "hidden_units": C.HIDDEN_UNITS,
        "cls_dropout": C.CLS_DROPOUT,
    }


class GFEDLDysHA(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg

        self.backbone = timm.create_model(cfg["backbone"], pretrained=cfg["pretrained"],
                                          features_only=True, out_indices=(3, 4))
        shallow_ch, deep_ch = self.backbone.feature_info.channels()

        self.gfem = GFEM(deep_ch, shallow_ch, cfg["gfem_hidden"], cfg["gfem_gate_dim"],
                         cfg["gfem_outer_sigmoid"], cfg["gfem_dropout"]) if cfg["use_gfem"] else None

        if cfg["use_attn_pool"]:
            self.pool = AttentionPooling(deep_ch, cfg["attn_heads"], cfg["hidden_units"], cfg["cls_dropout"])
        else:
            self.pool = GAPHead(deep_ch, cfg["hidden_units"], cfg["cls_dropout"])

        if cfg["use_glu"]:
            self.classifier = GatedLinearClassifier(cfg["hidden_units"], cfg["num_classes"], cfg["cls_dropout"])
        else:
            self.classifier = nn.Linear(cfg["hidden_units"], cfg["num_classes"])

    def forward(self, x):
        s2, s1 = self.backbone(x)
        f = self.gfem(s1, s2) if self.gfem is not None else s1
        return self.classifier(self.pool(f))


def build_model(overrides=None):
    cfg = default_model_cfg()
    cfg.update(overrides or {})
    return GFEDLDysHA(cfg)


class FocalLoss(nn.Module):
    def __init__(self, alpha=C.FOCAL_ALPHA, gamma=C.FOCAL_GAMMA):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits, target):
        ce = F.cross_entropy(logits.float(), target, reduction="none")
        p_t = torch.exp(-ce)
        return (self.alpha * (1 - p_t) ** self.gamma * ce).mean()
