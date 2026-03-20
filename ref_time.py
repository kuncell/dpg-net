import time
import torch
from model import Model

def benchmark(model, input_args, iters=100, warmup=10):
    model.eval()
    with torch.no_grad():
        # warmup
        for _ in range(warmup):
            _ = model(*input_args)
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        start = time.perf_counter()
        for _ in range(iters):
            _ = model(*input_args)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        end = time.perf_counter()

    avg_time = (end - start) / iters
    return avg_time

if __name__ == "__main__":
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    # 整个模型
    model = Model().to(device)
    x = torch.randn(1, 3, 512, 512).to(device)
    t = benchmark(model, (x,))
    print(f"Inference time: {t*1000:.2f} ms / image")
