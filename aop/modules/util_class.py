import torch
import torch.nn as nn


class Elementwise(nn.ModuleList):
    def __init__(self, modules):
        super(Elementwise, self).__init__(modules)

    def forward(self, inputs):
        features = inputs.split(1, dim=2)
        if len(self) != len(features):
            raise ValueError("The number of input features does not match the embedding modules.")
        outputs = [module(feature.squeeze(2)) for module, feature in zip(self, features)]
        return torch.cat(outputs, dim=2)
