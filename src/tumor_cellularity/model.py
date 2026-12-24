"""Four-head attention U-Net with a ResNet-34 encoder."""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

_PRETRAIN_WARNED = [False]


class ConvBlock(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.b = nn.Sequential(
            nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True),
            nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True))
    def forward(self, x): return self.b(x)


class AttentionGate(nn.Module):
    """alpha = sigmoid(psi^T ReLU(Wg g + Wx x)); output = alpha * x"""
    def __init__(self, fg, fl, fint):
        super().__init__()
        self.wg = nn.Sequential(nn.Conv2d(fg, fint, 1), nn.BatchNorm2d(fint))
        self.wx = nn.Sequential(nn.Conv2d(fl, fint, 1), nn.BatchNorm2d(fint))
        self.psi = nn.Sequential(nn.Conv2d(fint, 1, 1), nn.BatchNorm2d(1), nn.Sigmoid())
    def forward(self, g, x):
        return x * self.psi(F.relu(self.wg(g) + self.wx(x), inplace=True))


class FourHeadAttnUNet(nn.Module):
    """ResNet-34 encoder, attention-gated skips, four 1x1 heads on one shared tensor.
    forward() returns LOGITS (tumor, all-nuclei, marker, density), each (B,1,H,W)."""
    def __init__(self, pretrained=True):
        super().__init__()
        self.pretrained_loaded = False
        r = None
        if pretrained:
            try:
                r = torchvision.models.resnet34(
                    weights=torchvision.models.ResNet34_Weights.IMAGENET1K_V1)
                self.pretrained_loaded = True
            except Exception as e:
                if not _PRETRAIN_WARNED[0]:
                    print(f"  !! ImageNet weights unavailable ({type(e).__name__}); "
                          f"using random init. Check the internet connection to fix.")
                    _PRETRAIN_WARNED[0] = True
        if r is None:
            r = torchvision.models.resnet34(weights=None)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu)      # 64  @ 1/2
        self.pool = r.maxpool
        self.l1, self.l2, self.l3, self.l4 = r.layer1, r.layer2, r.layer3, r.layer4
        self.up4 = nn.ConvTranspose2d(512, 256, 2, 2); self.ag4 = AttentionGate(256, 256, 128); self.d4 = ConvBlock(512, 256)
        self.up3 = nn.ConvTranspose2d(256, 128, 2, 2); self.ag3 = AttentionGate(128, 128, 64);  self.d3 = ConvBlock(256, 128)
        self.up2 = nn.ConvTranspose2d(128, 64, 2, 2);  self.ag2 = AttentionGate(64, 64, 32);    self.d2 = ConvBlock(128, 64)
        self.up1 = nn.ConvTranspose2d(64, 64, 2, 2);   self.ag1 = AttentionGate(64, 64, 32);    self.d1 = ConvBlock(128, 64)
        self.up0 = nn.ConvTranspose2d(64, 32, 2, 2);   self.d0 = ConvBlock(32, 32)
        self.heads = nn.ModuleList([nn.Conv2d(32, 1, 1) for _ in range(4)])

    def encoder_parameters(self):
        mods = [self.stem, self.l1, self.l2, self.l3, self.l4]
        return [p for m in mods for p in m.parameters()]

    def forward(self, x):
        e0 = self.stem(x); e1 = self.l1(self.pool(e0)); e2 = self.l2(e1)
        e3 = self.l3(e2);  e4 = self.l4(e3)
        d = self.up4(e4); d = self.d4(torch.cat([self.ag4(d, e3), d], 1))
        d = self.up3(d);  d = self.d3(torch.cat([self.ag3(d, e2), d], 1))
        d = self.up2(d);  d = self.d2(torch.cat([self.ag2(d, e1), d], 1))
        d = self.up1(d);  d = self.d1(torch.cat([self.ag1(d, e0), d], 1))
        d = self.d0(self.up0(d))
        return tuple(h(d) for h in self.heads)
