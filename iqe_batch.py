r'''
Interval Quasimetric Embedding (IQE) -- batched.

Reference: Wang & Isola, "Improved Representation of Asymmetrical Distances with
Interval Quasimetric Embeddings", 2022. https://arxiv.org/abs/2211.15120

Per IQE component, for u, v in R^l (l = dim_per_component):

    d_i(u, v) = | union_{j=1..l} [ u_j , max(u_j, v_j) ] |        (Lebesgue measure)

A latent in R^{input_size} is reshaped to [k, l] with k = num_components; the k
components are reduced (sum / mean / max / maxmean) into the scalar distance.
Each d_i is an exact quasimetric -- identity d_i(u,u)=0 and the triangle inequality
d_i(u,w) <= d_i(u,v) + d_i(v,w) (because A_{uw} subset A_{uv} union A_{vw}, then use
subadditivity of measure) -- and the property survives sum/mean/max/maxmean. Hence
IQE is an exact quasimetric.

Two interchangeable component kernels, computing the same measure (they agree to
floating-point precision; sort-cummax sorts l endpoints, official sorts 2l):

    iqe_kernel_official    : official event-sweep (signed-count) formulation.
    iqe_kernel_sortcummax  : independent sort-left + cumulative-max formulation.

Both broadcast operands to a common shape BEFORE any order-dependent op
(sort / gather / cummax): these do not broadcast and `gather` silently reads a
wrong slice (it only requires index.size(d) <= input.size(d)) instead of erroring.

Public classes:
    IQE       : official kernel; `forward` broadcasts, so elementwise / cdist / pdist
                all follow from standard broadcasting (e.g. d(x[:, None], y)).
    IQEBatch  : sort-cummax kernel + explicit, memory-tiled cdist(X, Y) / pdist(X).
'''
from typing import Optional
import math
import torch
import torch.nn as nn


# --------------------------------------------------------------------------- #
# Component kernels. Contract: broadcastable inputs [..., l] -> output [...].  #
# --------------------------------------------------------------------------- #
@torch.jit.script
def iqe_kernel_official(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    r'''Official event-sweep IQE component (torch-quasimetric).'''
    D = x.shape[-1]
    valid = x < y
    xy = torch.cat(torch.broadcast_tensors(x, y), dim=-1)
    sxy, ixy = xy.sort(dim=-1)
    neg_inc_copies = torch.gather(valid, dim=-1, index=ixy % D) * torch.where(ixy < D, -1, 1)
    neg_inp_copies = torch.cumsum(neg_inc_copies, dim=-1)
    neg_f = (neg_inp_copies < 0) * (-1.)
    neg_incf = torch.cat([neg_f.narrow(-1, 0, 1), torch.diff(neg_f, dim=-1)], dim=-1)
    return (sxy * neg_incf).sum(-1)


def iqe_kernel_sortcummax(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    r'''Independent sort-left + cumulative-max IQE component.

    Sort the left endpoints x_(1) <= ... <= x_(l), carry the right endpoints
    r = max(x, y) along, and let R_s = max_{s'<=s} r_(s'). Then
        d_i = sum_{s<l} ( min(x_(s+1), R_s) - x_(s) ) + ( R_l - x_(l) ),
    which is the swept length of the interval union. Every term is >= 0.
    '''
    x, y = torch.broadcast_tensors(x, y)
    r = torch.maximum(x, y)                       # right endpoints
    xs, perm = torch.sort(x, dim=-1)              # sort left endpoints
    rs = torch.gather(r, dim=-1, index=perm)      # right endpoints in left-sorted order
    R = torch.cummax(rs, dim=-1).values           # running max of right endpoints
    gaps = torch.minimum(xs[..., 1:], R[..., :-1]) - xs[..., :-1]
    return gaps.sum(-1) + (R[..., -1] - xs[..., -1])


# --------------------------------------------------------------------------- #
# Reduction over the k components (last axis).                                #
# --------------------------------------------------------------------------- #
def reduce_components(c: torch.Tensor, reduction: str, alpha: torch.Tensor) -> torch.Tensor:
    if reduction == 'sum':
        return c.sum(-1)
    if reduction == 'mean':
        return c.mean(-1)
    if reduction == 'max':
        return c.amax(-1)
    if reduction == 'maxmean':
        return alpha * c.amax(-1) + (1.0 - alpha) * c.mean(-1)
    raise ValueError(f"unknown reduction: {reduction!r}")


# --------------------------------------------------------------------------- #
# Base module: parametrization + reshape + reduction. Subclasses set _components. #
# --------------------------------------------------------------------------- #
class _IQEBase(nn.Module):
    def __init__(self, input_size: int, dim_per_component: int = 16, *,
                 reduction: str = 'maxmean', alpha: float = 0.5):
        super().__init__()
        assert dim_per_component > 0, "dim_per_component must be positive"
        assert input_size % dim_per_component == 0, \
            f"input_size={input_size} not divisible by dim_per_component={dim_per_component}"
        self.input_size = input_size
        self.dim_per_component = dim_per_component                  # l
        self.num_components = input_size // dim_per_component        # k
        self.reduction = reduction
        # maxmean weight in (0, 1), sigmoid-parametrized and learnable.
        assert 0.0 < alpha < 1.0, "alpha must be in (0, 1)"
        self.raw_alpha = nn.Parameter(torch.tensor(math.log(alpha / (1.0 - alpha))))

    @property
    def alpha(self) -> torch.Tensor:
        return torch.sigmoid(self.raw_alpha)

    def _components(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        r'''Distance FROM x TO y. Inputs broadcastable [..., input_size] -> [...].
        cdist: forward(X[:, None], Y);  pdist: forward(X[:, None], X).'''
        x = x.unflatten(-1, (self.num_components, self.dim_per_component))
        y = y.unflatten(-1, (self.num_components, self.dim_per_component))
        return reduce_components(self._components(x, y), self.reduction, self.alpha)

    def extra_repr(self) -> str:
        return (f"input_size={self.input_size}, num_components={self.num_components}, "
                f"dim_per_component={self.dim_per_component}, reduction={self.reduction!r}")


# --------------------------------------------------------------------------- #
# Public classes.                                                             #
# --------------------------------------------------------------------------- #
class IQE(_IQEBase):
    r'''Faithful IQE using the official event-sweep kernel. `forward` broadcasts,
    so elementwise / cdist / pdist all follow from standard broadcasting.'''

    def _components(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return iqe_kernel_official(x, y)


class IQEBatch(_IQEBase):
    r'''IQE via the independent sort-cummax kernel, with explicit, memory-tiled
    matrix APIs. Mathematically identical to IQE (agrees to fp precision).'''

    def _components(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return iqe_kernel_sortcummax(x, y)

    def cdist(self, X: torch.Tensor, Y: torch.Tensor, chunk: Optional[int] = None) -> torch.Tensor:
        r'''Asymmetric distance matrix M[i, j] = d(X_i, Y_j).
        X: [N, input_size], Y: [M, input_size] -> [N, M].
        `chunk` tiles over source rows, bounding peak memory at O(chunk * M * k * l).'''
        if chunk is None:
            return self(X[:, None, :], Y[None, :, :])
        rows = [self(X[i:i + chunk, None, :], Y[None, :, :])
                for i in range(0, X.shape[0], chunk)]
        return torch.cat(rows, dim=0)

    def pdist(self, X: torch.Tensor, chunk: Optional[int] = None) -> torch.Tensor:
        r'''Asymmetric distance matrix M[i, j] = d(X_i, X_j) (exact zero diagonal).'''
        return self.cdist(X, X, chunk)
