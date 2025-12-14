import math
import torch


class SDE:
    def __init__(
        self, manifold,device
    ):
        self.manifold = manifold
        self.device= device
    def sample_uniform(self, num_samples):
        theta = torch.rand(num_samples) * 2 * torch.pi
        phi = torch.acos(2 * torch.rand(num_samples) - 1)

        x = torch.sin(phi) * torch.cos(theta)
        y = torch.sin(phi) * torch.sin(theta)
        z = torch.cos(phi)
        q = torch.stack([x, y, z], dim=1).to(self.device)
        return q
