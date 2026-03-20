from thop import profile, clever_format
import torch
from model import Model
if __name__ == "__main__":
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = Model().to(device)
    model.eval()

    # 假设输入是 (B, 3, H, W)
    dummy = torch.randn(1, 3, 512, 512).to(device)

    macs, params = profile(model, inputs=(dummy,), verbose=False)
    macs, params = clever_format([macs, params], "%.3f")

    print("MACs:", macs)
    print("Params:", params)
