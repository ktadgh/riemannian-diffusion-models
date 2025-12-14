import torch
from torch.autograd.functional import jacobian
from torch.func import jacrev, vmap, jvp

class Manifold:
    def __init__(self, constraints):
        self.constraints = constraints

    def G(self, x):
        """
        each g in gs should act on batches, eg lambda x: (x[:,0] -  x[:,1])**2
        :param gs: a list of tensor functions
        :return: a function sending a tensor to the stacked matrix of the functions of that tensor
        """
        g1 = torch.stack([g(x) for g in self.constraints], 1)

        return g1

    
    def J(self, x):
        "Returns the Jacobian function on the manifold."
        # # Function for a single sample
        def g_single(x_single):
            return self.G(x_single.unsqueeze(0)).squeeze(0)  # (m,)

        # Compute Jacobian for each batch element
        J_single = jacrev(g_single)

        return vmap(J_single)(x)  # (B, m, D)
    

    def projector(self,q):
        batch = q.shape[0]
        device, dtype = q.device, q.dtype
        q = q[...,:3]
        G = self.J(q)
        Q = torch.linalg.qr(G.mT).Q

        I = torch.eye(3, device=device, dtype=dtype).unsqueeze(0).expand(batch, -1,-1)
        try:
            P = I - Q@Q.mT
        except:
            raise ValueError(I.shape, Q.shape)
        return P.float()

    def project(self,q, x):
        P = self.projector(q)
        return (P @ x.unsqueeze(-1)).squeeze(-1)
    
    def manifold_divergence(self, func, x, dim=6):
        if not x.requires_grad:
            x = x.requires_grad_(True)

        batch = x.shape[0]
        L = self.projector(x)

        def aux_func(x1):
            x1 = x1.unsqueeze(0)
            score = func(x1).squeeze(0)
            return self.project(x1,score),score

        random_vecs = torch.randn(batch,3,2)

        tangent_vecs = L@random_vecs

        additional_vecs = torch.randn(batch,3,1)
        full_matrix = torch.cat([tangent_vecs, additional_vecs], dim=2)

        jacobian_function = vmap(jacrev(aux_func, has_aux=True))
        jacobian, output = jacobian_function(x)
        jacobian = jacobian.squeeze()[:, :3, :3]

        Q,_ = torch.linalg.qr(full_matrix)

        try:
            matrix = (L@Q).mT @ jacobian @ (L@Q)
        except:
            raise ValueError(Q.shape, L.shape, jacobian.shape, output.shape)
        tr = matrix.diagonal(offset=0, dim1=-2, dim2=-1).sum(dim=-1)

        return tr, output

    def nearest_point_projector(self,x):
        return x / torch.norm(x, dim=-1, keepdim=True)