import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from Build_Pytorch_model import DNNRegressor, MetricTracker


def main():
    model = DNNRegressor(in_size=217, n_hidden_layers=1, layer_sizes=[64], dropout=0.1)
    features = torch.randn(8, 217)
    output = model(features)
    assert set(output) == {"mean"}
    assert output["mean"].shape == (8, 1)
    output["mean"].pow(2).mean().backward()
    assert any(parameter.grad is not None for parameter in model.parameters())
    metrics = MetricTracker()
    metrics.update(output["mean"].detach(), torch.zeros_like(output["mean"]), torch.tensor(0.2))
    assert metrics.compute_rmse() >= 0
    assert abs(metrics.compute_loss() - 0.2) < 1e-6
    print("DNN forward/backward and metric tracking: PASS")


if __name__ == "__main__":
    main()
