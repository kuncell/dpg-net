import torch
from torch import nn
from mmcv.ops import MultiScaleDeformableAttention

def adjust_scale_strategy(in_channels, out_channel=256, downsample_idx=None):
    """
    调整通道数和分辨率的策略
    :param in_channels: 输入特征图的通道数列表
    :param out_channel: 输出特征图的通道数
    :param downsample_idx: 需要下采样的特征图的下标 默认是下采样最后这个下标
    :return: nn.ModuleList 包含调整后的特征图处理模块
    """
    if downsample_idx is None:
        downsample_idx = [False, False, False, False]
    op = nn.ModuleList()
    for i, c in enumerate(in_channels):
        if downsample_idx[i]:
            op.append(nn.Sequential(
                nn.Conv2d(c, out_channel, kernel_size=3, stride=2, padding=1, bias=False),
                nn.GroupNorm(num_groups=32, num_channels=out_channel),
                nn.ReLU(inplace=True)
                ))
        else:
            op.append(nn.Sequential(
                nn.Conv2d(c, out_channel, kernel_size=1, stride=1, bias=False),
                nn.GroupNorm(num_groups=32, num_channels=out_channel),
                nn.ReLU(inplace=True)
            ))
    return op


class GCCM(nn.Module):
    """
    Global Context Cascade Module
    """
    def __init__(self, in_channels, device, downsample_idx=None, embed_dims=256):
        super().__init__()
        # 实例化 mmcv 提供的 MSDeformAttn
        self.my_attention = MultiScaleDeformableAttention(batch_first=True,
                                                          num_levels=len(in_channels),
                                                          embed_dims=embed_dims)
        self.device = device
        self.adjust_scale_op = adjust_scale_strategy(in_channels=in_channels,
                                                     out_channel=embed_dims,
                                                     downsample_idx=downsample_idx)

        self.res_proj = nn.ModuleList([
            nn.Conv2d(embed_dims, embed_dims, 1, bias=False) for _ in in_channels
            ])
        # 将所有残差连接的权重初始化为 0
        for proj in self.res_proj:
            nn.init.zeros_(proj.weight)


    def get_reference_points(self, spatial_shapes, batchsize):
        valid_ratios = torch.ones(batchsize, len(spatial_shapes), 2, device=self.device)
        reference_points_list = []
        for lvl, (H_, W_) in enumerate(spatial_shapes):

            ref_y, ref_x = torch.meshgrid(torch.linspace(0.5, H_ - 0.5, H_, dtype=torch.float32, device=self.device),
                                            torch.linspace(0.5, W_ - 0.5, W_, dtype=torch.float32, device=self.device),
                                            indexing='ij' )
            ref_y = ref_y.reshape(-1)[None] / (valid_ratios[:, None, lvl, 1] * H_)
            ref_x = ref_x.reshape(-1)[None] / (valid_ratios[:, None, lvl, 0] * W_)
            ref = torch.stack((ref_x, ref_y), -1)
            reference_points_list.append(ref)
        reference_points = torch.cat(reference_points_list, 1)
        reference_points = reference_points[:, :, None] * valid_ratios[:, None]
        return reference_points


    def forward(self, input_feats):
        """
        :param input_feats: List[(B, C, H, W)]
        """
        # 对各尺度做 1×1 / 3×3 压缩以及调整通道数，保持列表顺序不变
        feats = [self.adjust_scale_op[i](f) for i, f in enumerate(input_feats)]
        # 获得 batchsize
        batchsize = feats[0].shape[0]
        channel = feats[0].shape[1]

        # 录各尺度 H×W 及其在 value 中的起止位置
        spatial_shapes = torch.as_tensor(
            [[f.shape[-2], f.shape[-1]] for f in feats], dtype=torch.long, device=self.device)
        # flatten后所有特征图对应的起始索引
        level_start_index = torch.cat([
            spatial_shapes.new_zeros(1),
            (spatial_shapes[:, 0] * spatial_shapes[:, 1]).cumsum(0)[:-1]
            ])
        # 生成 value
        token_per_lvl = (spatial_shapes[:, 0] * spatial_shapes[:, 1])
        total_len = int(token_per_lvl.sum())
        value = feats[0].new_empty(batchsize, total_len, channel)
        for lvl in range(len(feats)):
            start = level_start_index[lvl]
            L = token_per_lvl[lvl]
            value[:, start:start + L] = feats[lvl].flatten(2).transpose(1, 2)

        # 切片 query 对应的一段
        ref_all  = self.get_reference_points(spatial_shapes, batchsize)

        output_feats = []
        for i in range(len(feats)):
            q_feat = feats[i]
            H, W = q_feat.shape[-2], q_feat.shape[-1]
            query = q_feat.flatten(2).transpose(1, 2)

            start = level_start_index[i]
            length = H * W
            reference_points = ref_all[:, start:start + length, :, :]

            atten_feat = self.my_attention(
                query=query,
                reference_points=reference_points,
                value=value,
                spatial_shapes=spatial_shapes,
                level_start_index=level_start_index
            )

            atten_feat = atten_feat.view(batchsize, H, W, -1).permute(0, 3, 1, 2)

            # 残差连接，注意力初始权重是 0
            # 强化后的特征图
            enhanced_feat = self.res_proj[i](atten_feat) + feats[i]
            output_feats.append(enhanced_feat)
            # 原地写回 value
            value = value.clone()
            value[:, start:start + length] = enhanced_feat.flatten(2).transpose(1, 2)

        return output_feats


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    N, C, H0, W0 = 1, 256, 96, 96
    feat1 = torch.rand(N, C, H0, W0, device=device)
    feat2 = torch.rand(N, C*2, H0 // 2, W0 // 2, device=device)
    feat3 = torch.rand(N, C*4, H0 // 4, W0 // 4, device=device)
    feat4 = torch.rand(N, C*8, H0 // 8, W0 // 8, device=device)
    # get input ---- test1
    feats = [feat4, feat3, feat2, feat1]
    channels = [f.shape[1] for f in feats]
    model = GCCM(in_channels = channels,
                 device=device, )
    model.to(device)
    model.eval()
    # 输入feat
    print(f"input:{[i.shape for i in feats]}")
    outputs = model(feats)
    print(f"output shape {[o.shape for o in outputs]}")
    print("=========================")
