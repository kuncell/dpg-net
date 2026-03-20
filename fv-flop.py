import torch
from model import Model

from fvcore.nn import FlopCountAnalysis, parameter_count_table


if __name__ == "__main__":
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = Model().to(device)
    model.eval()

    dummy = torch.randn(1, 3, 512, 512).to(device)

    # 1) FLOPs
    flops = FlopCountAnalysis(model, dummy)
    total_flops = flops.total()  # number of operations

    # 2) Params（只统计可训练参数，和你 thop 的 Params 口径更接近）
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"FLOPs: {total_flops/1e9:.3f} G")
    print(f"Params: {total_params/1e6:.3f} M")

