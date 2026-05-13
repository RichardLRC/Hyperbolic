"""
Poincaré ball operations via geoopt.

Thin wrapper around geoopt.PoincareBall for convenience.
"""

import torch
import geoopt
from functools import lru_cache


@lru_cache(maxsize=8)
def get_ball(c: float = 1.0):
    """Get a cached PoincareBall manifold with given curvature."""
    return geoopt.PoincareBall(c=c)


def exp_map_zero(v, c=1.0):
    """Exponential map at origin."""
    ball = get_ball(c)
    return ball.expmap0(v)


def log_map_zero(y, c=1.0):
    """Logarithmic map at origin."""
    ball = get_ball(c)
    return ball.logmap0(y)


def poincare_distance(u, v, c=1.0):
    """Geodesic distance between two points on the Poincaré ball."""
    ball = get_ball(c)
    return ball.dist(u, v)


def mobius_add(x, y, c=1.0):
    """Möbius addition."""
    ball = get_ball(c)
    return ball.mobius_add(x, y)


def project(x, c=1.0):
    """Project a point onto the Poincaré ball (ensure it's inside)."""
    ball = get_ball(c)
    return ball.projx(x)


def geodesic_interpolation(u, v, t, c=1.0):
    """Interpolate along the geodesic from u to v at parameter t ∈ [0, 1].

    Uses: γ(t) = u ⊕ (t ⊗ (⊖u ⊕ v))
    """
    ball = get_ball(c)
    neg_u = -u
    diff = ball.mobius_add(neg_u, v)
    # Möbius scalar multiplication (geoopt requires tensor for r)
    t_tensor = torch.tensor(t, dtype=diff.dtype, device=diff.device) if not isinstance(t, torch.Tensor) else t
    scaled = ball.mobius_scalar_mul(t_tensor, diff)
    return ball.mobius_add(u, scaled)


def dist_to_geodesic(point, geo_start, geo_end, c=1.0, num_samples=50):
    """Approximate distance from a point to the geodesic between geo_start and geo_end."""
    t_vals = torch.linspace(0, 1, num_samples, device=point.device)
    ball = get_ball(c)

    min_dist = float('inf')
    for t in t_vals:
        geo_point = geodesic_interpolation(geo_start, geo_end, t.item(), c)
        d = ball.dist(point.unsqueeze(0), geo_point.unsqueeze(0)).item()
        if d < min_dist:
            min_dist = d
    return min_dist


def log_map(x, y, c=1.0):
    """Logarithmic map at point x: maps y back to the tangent space at x.

    This is needed for geodesic navigation: log_x(y) gives the tangent vector
    at x pointing toward y.
    """
    ball = get_ball(c)
    return ball.logmap(x, y)


def tangent_cosine(x, y, z, c=1.0):
    """Cosine of the angle at x between geodesics toward y and toward z.

    Computes cos(angle) = <log_x(y), log_x(z)> / (||log_x(y)|| · ||log_x(z)||)
    in the tangent space at x.

    Used in geodesic navigation: measures how well neighbor z aligns
    with the geodesic direction from x toward y.
    """
    v_y = log_map(x, y, c)  # tangent vector toward y
    v_z = log_map(x, z, c)  # tangent vector toward z

    # Inner product in tangent space (Euclidean inner product on tangent vectors)
    dot = (v_y * v_z).sum(dim=-1)
    norm_y = v_y.norm(dim=-1).clamp(min=1e-8)
    norm_z = v_z.norm(dim=-1).clamp(min=1e-8)

    return dot / (norm_y * norm_z)


def geodesic_direction_score(v_curr, v_target, neighbor, c=1.0, alpha=0.5, beta=1.0):
    """Score a neighbor node for geodesic navigation.

    score = α · cos θ + (1-α) · exp(-β · d_K(v_curr, neighbor))

    where cos θ is the alignment between the geodesic direction (v_curr → v_target)
    and the direction toward the neighbor.

    Args:
        v_curr: current node embedding in Poincaré ball
        v_target: target node (e2) embedding
        neighbor: candidate neighbor embedding
        c: curvature
        alpha: balance between direction alignment and distance
        beta: distance decay rate
    """
    cos_theta = tangent_cosine(v_curr, v_target, neighbor, c)
    dist = poincare_distance(v_curr.unsqueeze(0), neighbor.unsqueeze(0), c).squeeze()
    return alpha * cos_theta + (1 - alpha) * torch.exp(-beta * dist)


def batch_geodesic_direction_score(v_curr, v_target, neighbors, c=1.0, alpha=0.5, beta=1.0):
    """Batch score all neighbors at once for geodesic navigation.

    Args:
        v_curr: current node embedding (dim,)
        v_target: target node embedding (dim,)
        neighbors: all candidate neighbor embeddings (N, dim)
        c: curvature
        alpha: balance between direction alignment and distance
        beta: distance decay rate

    Returns:
        scores: (N,) tensor of scores
    """
    ball = get_ball(c)
    N = neighbors.shape[0]

    # log_map at v_curr toward v_target: tangent direction (dim,)
    v_dir = ball.logmap(v_curr.unsqueeze(0), v_target.unsqueeze(0)).squeeze(0)

    # log_map at v_curr toward each neighbor: (N, dim)
    v_curr_exp = v_curr.unsqueeze(0).expand(N, -1)
    v_neighbors = ball.logmap(v_curr_exp, neighbors)

    # cos theta: batch dot product
    dot = (v_dir.unsqueeze(0) * v_neighbors).sum(dim=-1)  # (N,)
    norm_dir = v_dir.norm().clamp(min=1e-8)
    norm_neighbors = v_neighbors.norm(dim=-1).clamp(min=1e-8)  # (N,)
    cos_theta = dot / (norm_dir * norm_neighbors)

    # poincare distance: batch
    dists = ball.dist(v_curr_exp, neighbors)  # (N,)

    return alpha * cos_theta + (1 - alpha) * torch.exp(-beta * dists)


def node_depth(z_H, c=1.0):
    """Compute depth (distance from origin) for points in the Poincaré ball.

    Depth = d(0, z_H) = (2/sqrt(c)) * atanh(sqrt(c) * ||z_H||)
    General nodes: small depth (near origin)
    Specific nodes: large depth (near boundary)
    """
    ball = get_ball(c)
    origin = torch.zeros_like(z_H)
    return ball.dist(origin, z_H)