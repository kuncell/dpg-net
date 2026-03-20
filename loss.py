import torch
import torch.nn.functional as F
from typing import List, Tuple

print("dice + bce")

def dice_loss(prob: torch.Tensor,
            targets: torch.Tensor,
            eps: float = 1e-6) -> torch.Tensor:
    """
    计算Dice Loss。
    输入 prob 是经过 sigmoid 激活的概率图。
    """
    intersection = (prob * targets).sum(dim=(1, 2, 3))
    union = prob.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3))

    # .mean() 会计算批次中所有样本损失的平均值
    dice_coefficient = (2. * intersection + eps) / (union + eps)
    return (1. - dice_coefficient).mean()


def binary_cross_entropy_loss(logits: torch.Tensor,
                              targets: torch.Tensor) -> torch.Tensor:
    """
    计算二值交叉熵损失。
    输入 logits 是未经 sigmoid 激活的原始数值。
    使用了数值稳定的 with_logits 版本。
    """
    # 使用 PyTorch 内置的稳定版本计算 BCE Loss
    return F.binary_cross_entropy_with_logits(logits, targets)


def combo_loss_single_scale(logits: torch.Tensor,
                            targets: torch.Tensor,
                            bce=0.7, w_dice=0.3) -> torch.Tensor:
    """
    计算单个尺度的组合损失。
    它接收原始 logits，并为不同的损失函数分发正确的输入格式。
    """
    # 1. 为 Dice Loss 准备概率输入
    prob = torch.sigmoid(logits)

    # 2. 计算 bce Loss (接收原始 logits)
    l_foc = binary_cross_entropy_loss(logits, targets)

    # 3. 计算 Dice Loss (接收概率 prob)
    l_dice = dice_loss(prob, targets)

    return bce * l_foc + w_dice * l_dice


def deep_supervision_loss(logits_list: List[torch.Tensor],
                            gt_mask: torch.Tensor,
                            output_weights: Tuple[float, ...] = (0.3, 0.7, 1.0)) -> torch.Tensor:
    """
    最终的主损失函数，用于计算所有尺度的总损失。
    现在使用二值交叉熵损失（BCE Loss）。

    Args:
        logits_list (List[torch.Tensor]): 模型不同尺度输出的 logits 列表。
                                           每个张量的形状为 [B, 1, H, W]。
        gt_mask (torch.Tensor): Ground truth 掩码，形状为 [B, 1, H, W]。
        output_weights (Tuple[float, ...]): 每个尺度对应的深度监督权重。
    """
    assert len(logits_list) == len(output_weights), \
        f"logits_list length should be same as output_weights length"

    expected_shape = gt_mask.shape[-2:]
    for logits in logits_list:
        assert logits.shape[-2:] == expected_shape, \
            f"Shape mismatch: logit shape {logits.shape[-2:]} does not match gt_mask shape {expected_shape}"

    total_loss = torch.tensor(0.0, device=gt_mask.device)

    # 遍历每个尺度的输出和对应的权重
    for weight, logits in zip(output_weights, logits_list):

        # 计算当前尺度的二值交叉熵损失
        loss_single_scale = combo_loss_single_scale(logits, gt_mask)

        # 根据深度监督权重，累加到总损失
        total_loss += weight * loss_single_scale

    return total_loss