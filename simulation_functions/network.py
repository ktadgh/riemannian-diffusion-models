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


import torch
import torch.nn as nn
import torch.optim as optim

class SigmoidFlowNetwork(nn.Module):
    def __init__(self, input_dim=1, hidden_dim=64, num_layers=3, T=10):
        super(SigmoidFlowNetwork, self).__init__()
        
        # List to hold layers
        layers = []
        layers.append(nn.Linear(input_dim, hidden_dim))

        # Create hidden layers
        for _ in range(num_layers-1):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.Sigmoid())
        
        # Create the final output layer
        layers.append(nn.Linear(hidden_dim, input_dim))
        
        # Stack layers into a sequential module
        self.network = nn.Sequential(*layers)
        
        self.final = nn.Sigmoid()
        # Scaling flow factor to map output to [0, T]
        self.T = 1.0
        self.alpha = nn.Parameter(torch.tensor([1.0]))

    def forward(self, u):
        """
        Apply the sigmoid flow transformation to the uniform input u.
        u: input sample from a uniform distribution [0, 1]
        Returns: transformed sample s mapped to the range [0, T]
        """
        # Apply deep sigmoid flow
        try:
            y = self.network(u)
        except:
            raise ValueError(u.shape,u.dtype, self.network)
        # Scale to the desired range [0, T]
        s = (self.final(self.alpha)* u + (1-self.final(self.alpha)) * self.final(y)) * self.T
        return s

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

        self.importance_sampler = SigmoidFlowNetwork()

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
        loss2= loss*2
        return loss.mean(), loss2.mean()
