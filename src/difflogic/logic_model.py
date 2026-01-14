    # src/difflogic/logic_model.py

import torch
from difflogic import LogicLayer, GroupSum

class DifflogicModel(torch.nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim=16000):
        super(DifflogicModel, self).__init__()
        self.model = torch.nn.Sequential(
            torch.nn.Flatten(),
            LogicLayer(input_dim, hidden_dim),
            LogicLayer(hidden_dim, hidden_dim),
            LogicLayer(hidden_dim, hidden_dim),
            LogicLayer(hidden_dim, hidden_dim),
            LogicLayer(hidden_dim, hidden_dim),
            GroupSum(k=output_dim, tau=30)
        )

    def forward(self, x):
        return self.model(x)
