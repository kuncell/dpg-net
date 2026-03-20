import torch
from torch import nn
import dual_attention

class GatedFusionBlock(nn.Module):
    def __init__(self, x_channel, gn_group):
        super(GatedFusionBlock, self).__init__()
        self.gate_conv = nn.Sequential(
            nn.Conv2d(x_channel * 2, x_channel, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(gn_group, x_channel),
            nn.ReLU(inplace=True),
            nn.Conv2d(x_channel, x_channel, kernel_size=1, bias=False),
            nn.Sigmoid()
        )
        # 门控全关
        nn.init.zeros_(self.gate_conv[-2].weight)

        self.refine = nn.Sequential(
            nn.Conv2d(x_channel, x_channel, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(gn_group, x_channel),
            nn.ReLU(inplace=True)
        )


    def forward(self,  x1, x2):
        assert x1.shape[-2:] == x2.shape[-2:]

        gate = self.gate_conv(torch.cat([x1, x2], dim=1))

        fused_features = x1 + (x2 * gate)

        refined_features = self.refine(fused_features)

        return refined_features


class PGGM(nn.Module):
    """
    Progressive Gated Guidance Module
    """
    def __init__(self, in_c1, in_c2, gate_gn_group, multiple=1, attention_r = 2):
        super(PGGM, self).__init__()
        self.upSample = nn.Sequential(
            # 先使用 1 x 1 降低维度
            nn.Conv2d(in_c1, in_c1//4, kernel_size=1, bias=False),
            # 再进行上采样
            nn.Conv2d(in_c1//4, in_c1//4 * multiple * multiple,
                      kernel_size=3, stride=1, padding=1, bias=False),
            nn.PixelShuffle(multiple),
            # 将 x1 统一到 x2 的维度
            nn.Conv2d(in_c1//4, in_c2, kernel_size=3, stride=1, padding=1, bias=False)
        )

        self.gate = GatedFusionBlock(in_c2, gate_gn_group)

        self.attention = dual_attention.DA(256, r = attention_r)

    def forward(self, x1, x2):
        # x1 上采样 到 x2 的空间分辨率
        # 同时通道数调整到 和 x2 相同
        x1 = self.upSample(x1)
        # x1 和 x2 进行融合
        fine = self.gate(x1, x2)
        # 注意力
        fine = self.attention(fine)
        return fine


if __name__ == "__main__":
    print("test1")
    x = torch.randn(1, 256, 32, 32)
    stage_feat = torch.randn(1, 256, 64, 64)
    model = PGGM(in_c1=256, in_c2=256, gate_gn_group=32, multiple=2)
    output = model(x, stage_feat)
    print(output.shape)  # 应该输出 (1, 256, 64, 64)
    print("test2")
    x = torch.randn(1, 256, 64, 64)
    stage_feat = torch.randn(1, 256, 128, 128)
    model = PGGM(in_c1=256, in_c2=256, gate_gn_group=32, multiple=2)
    output = model(x, stage_feat)
    print(output.shape)  # 应该输出 (1, 256, 128, 128)
    print("test3")
    x = torch.randn(1, 256, 128, 128)
    stage_feat = torch.randn(1, 256, 256, 256)
    model = PGGM(in_c1=256, in_c2=256, gate_gn_group=32, multiple=2)
    output = model(x, stage_feat)
    print(output.shape)  # 应该输出 (1, 256, 256, 256)
