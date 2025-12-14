import torch
from torch import nn
import numpy as np
from torch.autograd import gradcheck
import random

class GaussianFourierProjection(nn.Module):
    """Gaussian random features for encoding time steps."""

    def __init__(self, embed_dim, scale=0.1):
        super().__init__()
        # Randomly sample weights during initialization. These weights are fixed
        # during optimization and are not trainable.
        self.W = nn.Parameter(
            (torch.randn(embed_dim // 2) * scale).cpu(), requires_grad=False
        )

    def forward(self, x):
        x = x.reshape(-1)
        x_proj = x[:, None] * self.W[None, :] * 2 * torch.pi
        pr = torch.cat([torch.sin(x_proj), torch.cos(x_proj)], dim=-1)
        return pr


class ScoreNet(nn.Module):
    """A deeper time-dependent score-based model for manifold-constrained diffusion."""

    def __init__(self, manifold, sde, embed_dim=256, depth=8):
        super().__init__()
        # Time embedding components
        self.manifold = manifold
        self.GFP = GaussianFourierProjection(embed_dim=embed_dim)
        self.embed = nn.Sequential(self.GFP, nn.Linear(embed_dim, embed_dim))
        self.layers = []

        self.layers.append(nn.Linear(3,embed_dim))


        for i in range(depth-1):
            self.layers.append(self.sin_act)
            self.layers.append(nn.Linear(embed_dim,embed_dim))
        
        self.layers.append(self.sin_act)
        self.layers.append(nn.Linear(embed_dim,3))


    def forward(self, x, t):
        # Ensure the input tensor is 2D
        if x.ndim == 1:
            x = x.unsqueeze(0)

        # Process time embedding
        time_embed = self.embed(t)
        
        # Pass through the layers
        h = x[...,:3]
        for i,layer in enumerate(self.layers[:-1]):
            if i % 2 ==1:
                h = layer(h) + time_embed
            else:
                h = layer(h)
                
        # Final layer
        h = self.layers[-1](h)  # This is the last linear layer

        return h

    def sin_act(self,x):
        return torch.sin(x)

    def get_score_and_divergence(self, input, t, n_estimates=5):
        model = self.get_qp_model(input[:, :3], t)
        output = model(input)

        divergences = []
        for _ in range(n_estimates):
            v = torch.randn_like(output)
            Jv = torch.autograd.grad(
                output, input, v, create_graph=True, materialize_grads=True
            )[0]
            divergences.append((Jv * v).sum(dim=-1))

        divergence = torch.stack(divergences, dim=0).mean(0)
        return output, divergence

    def forward_xpt(self,xpt):
        x = xpt[...,:3]
        t = xpt[...,3:]
        return self.forward(x,t)

    def loss(
        self, sim_xpt
    ):  # TODO can make this more efficient, can get jacobian and outputs with one forward pass.
        """The loss function for training score-based generative models."""

        sim_xp = self.manifold.nearest_point_projector(sim_xpt[:, :3]).detach()
        sim_t = sim_xpt[:, 3:].detach()
        sim_xpt = torch.cat([sim_xp, sim_t], dim=-1)
        sim_xpt.requires_grad_(True)
        
        div, score = self.manifold.manifold_divergence(self.forward_xpt, sim_xpt)
        score = score.squeeze(1)

        loss = (1 / 2) * torch.linalg.vector_norm(score, dim=-1) ** 2 + div

        return loss.mean()
