import torch
from tqdm import tqdm
import sympy as sp
import numpy as np
import math
from torch.func import jacrev, vmap
from torchdiffeq import odeint


class SDEIntegrator:
    def __init__(self, manifold, sde):
        self.manifold = manifold
        self.sde = sde



    def timescale(self, t):
        return 4* t **4
    
    def divergence(self, x, create_graph=False):
        projector = self.manifold.projectorsq(create_graph=create_graph)

        J = vmap(jacrev(projector))(x)
        J = torch.diagonal(J, dim1=2, dim2=3)
        return J.sum(dim=2)


    def forward_strat_heun_step(self,x, dt,t):
        # Euler step (predictor)
        dB_t = torch.randn_like(x) * torch.sqrt(torch.tensor(dt*self.timescale(t)))
        x_t1_pred = x + self.manifold.project(x,dB_t)

        # Corrector step
        x_t1 = x + 0.5 * (self.manifold.project(x,dB_t) + self.manifold.project(x_t1_pred,dB_t))

        x_t1_projected = self.manifold.nearest_point_projector(x_t1)

        return x_t1_projected


    def reverse_strat_heun_step(self,score_fn, x, dt,t):
        dB_t = torch.randn_like(x) * torch.sqrt(torch.tensor(dt*self.timescale(t)))

        score_x = score_fn(x, t)  
        
        # Predictor step (Euler step)
        x_t1_pred = x + score_x * dt + self.manifold.project(x,dB_t)  # Assuming projector(x) is the gradient of log p(x,t)

        score_x_t1_pred = score_fn(x_t1_pred, t)  # Evaluate score function at predicted point
        
        x_t1 = x + 0.5 * (score_x + score_x_t1_pred) * dt + 0.5 * ((self.manifold.projector(x) + self.manifold.projector(x_t1_pred)) @ dB_t.unsqueeze(-1)).squeeze(-1)

        x_t1_projected = self.manifold.nearest_point_projector(x_t1)

        return x_t1_projected
    

    def forward_integrator(self,x, steps=100):
        dt = (1.0/steps)
        xs = []
        xs.append(x)
        for step in range(steps):
            t = step*dt
            x=self.forward_strat_heun_step(x, dt,t)
            xs.append(x)
        xs = torch.stack(xs, dim =1)
        return xs
    

    def reverse_integrator(self,score_fn,x, steps=100):
        dt = torch.tensor(1.0/steps)
        for step in range(steps):
            t = 1.0 - step*dt
            x=self.reverse_strat_heun_step(score_fn,x, dt,t)
        return x
    

class ODEIntegrator:
    def __init__(self, manifold, sde):
        self.manifold = manifold
        self.sde = sde

    def timescale(self, t):
        return 4* t **4

    def dxdt(self,x,t,score_fn):
        dx = 0.5 * self.manifold.project(x, score_fn(x,t))
        return dx


    def dxdt_div(self, t, z, score_fn):
        """
        This function defines the system of ODEs that we will integrate.
        z is the concatenation of [x(t), log_prob(t)].

        Parameters:
        - t: time (in reversal)
        - z: concatenated vector of [x(t), log_prob(t)]
        - score_fn: score function (e.g., gradient of log-probability)
        """
        x_t = z[...,:-1]
        t1 = 1.0 - t
        def dxdt_for_div(x):
            return self.dxdt(x,t1,score_fn)
        
        divergence, output = self.manifold.manifold_divergence(dxdt_for_div,x_t)  # Divergence at x(t)
        dz = torch.cat([output, -divergence.unsqueeze(-1)], dim=-1)
        return self.timescale(t1)*dz


    def reverse_integrator(self, score_fn, x, steps=100):
        """
        Integrates the ODE system that includes both state evolution and log-probability evolution.
        """
        t0, tf = 0.0, 1.0
        t_span = torch.linspace(t0, tf, steps)

        initial_state = torch.cat([x, torch.log(torch.tensor(4 * torch.pi)).unsqueeze(-1).unsqueeze(-1).broadcast_to(x.shape[0],1)], dim = -1)  # [x0, log_prob0]
        
        def ode_func(t, z):
            return self.dxdt_div(t, z, score_fn)

        solution = odeint(
            ode_func,
            initial_state,
            t_span,
            method='dopri5'
        )

        final_x = solution[-1,:, :-1]
        final_log_prob = solution[-1,:, -1]
        
        return final_x, final_log_prob
