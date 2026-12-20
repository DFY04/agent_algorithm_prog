"""在 PyCharm 中直接运行，检查当前解释器和短训练。无需下载数据。"""
import sys
from importlib.util import find_spec
from pathlib import Path


def main():
    print("Python", sys.version.split()[0], sys.executable, flush=True)
    expected = Path(__file__).resolve().parent / ".venv"
    if Path(sys.prefix) != expected:
        print("建议切换到", expected / "Scripts" / "python.exe")

    import torch
    import torchvision
    import transformers
    import numpy as np
    import pandas as pd
    import sklearn
    import scipy
    import seaborn
    import ipykernel
    from matplotlib.figure import Figure
    from sklearn.datasets import load_digits

    for package in (np, pd, scipy, sklearn, seaborn, ipykernel, torch, torchvision, transformers):
        print(package.__name__, package.__version__)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("设备", torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU")
    torch.manual_seed(42)
    x, y = load_digits(return_X_y=True)
    x = torch.as_tensor(x[:128], dtype=torch.float32, device=device) / 16
    y = torch.as_tensor(y[:128], dtype=torch.long, device=device)
    model = torch.nn.Linear(64, 10).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.2)
    history = []
    for _ in range(20):
        optimizer.zero_grad()
        loss = torch.nn.functional.cross_entropy(model(x), y)
        history.append(loss.item())
        loss.backward()
        optimizer.step()
    if not np.isfinite(history).all() or history[-1] >= history[0]:
        raise RuntimeError("训练异常，请检查设备和依赖")
    fig = Figure()
    fig.subplots().plot(history)
    print(f"20 步训练通过，损失 {history[0]:.4f} -> {history[-1]:.4f}")
    for name in ("lab", "tiny"):
        spec = find_spec(name)
        print(name, spec.origin if spec else "未连接到本机 90 天课程目录")


if __name__ == "__main__":
    main()
