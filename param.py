import torch

from model import  Model

def count_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)

if __name__ == "__main__":

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    m = Model().to(device)
    print("Total params:", count_params(m) / 1e6, "M")
    gccm = m.atten  # 你的 GCCM 模块
    print("GCCM params:", count_params(gccm) / 1e6, "M")

