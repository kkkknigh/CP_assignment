"""
Blinn-Phong reflection model — numpy (Task 1) and PyTorch (Task 2) versions.
"""
import numpy as np


def render_np(world_xyz, normal, kd, ks, ka, light_positions, light_intensities):
    """
    Compute Blinn-Phong shading in linear space (numpy, non-differentiable).

    Args:
        world_xyz:        [H, W, 3] world coordinates
        normal:           [H, W, 3] surface normals (unit length)
        kd:               [H, W, 3] diffuse albedo (RGB)
        ks:               [H, W, 3] specular albedo (RGB)
        ka:               [H, W]    shininess exponent (scalar per pixel)
        light_positions:  [N, 3]    light XYZ positions
        light_intensities:[N, 3]    light RGB intensities

    Returns:
        shading_diffuse:  [H, W, 3] diffuse shading S_d
        shading_specular: [H, W, 3] specular shading S_s
        image:            [H, W, 3] final linear intensity I_p
    """
    # View direction: camera at origin, pointing +Z
    view_dir = -world_xyz
    view_norm = np.linalg.norm(view_dir, axis=-1, keepdims=True)
    view_norm = np.maximum(view_norm, 1e-10)
    v = view_dir / view_norm

    shading_diffuse = np.zeros_like(world_xyz)
    shading_specular = np.zeros_like(world_xyz)

    for light_pos, light_rgb in zip(light_positions, light_intensities):
        # Direction from surface to light
        light_dir = light_pos - world_xyz  # [H, W, 3]
        dist_sq = np.sum(light_dir ** 2, axis=-1, keepdims=True)  # [H, W, 1]
        dist_sq = np.maximum(dist_sq, 1e-10)
        dist = np.sqrt(dist_sq).squeeze(-1)  # [H, W]

        l_norm = light_dir / dist[..., np.newaxis]  # [H, W, 3]

        # Half vector h = normalize(l + v)
        h = l_norm + v
        h_norm = np.linalg.norm(h, axis=-1, keepdims=True)
        h_norm = np.maximum(h_norm, 1e-10)
        h = h / h_norm

        # Dot products
        ndotl = np.maximum(np.sum(normal * l_norm, axis=-1), 0.0)  # [H, W]
        ndoth = np.maximum(np.sum(normal * h, axis=-1), 0.0)       # [H, W]

        # Falloff: I_m / D_m^2
        falloff = light_rgb / dist_sq  # [H, W, 3]

        # Diffuse: S_d += (I_m / D_m^2) * (1/π) * max(n·l, 0)
        shading_diffuse += falloff * (1.0 / np.pi) * ndotl[..., np.newaxis]

        # Specular: S_s += (I_m / D_m^2) * (k_a+2)/(2π) * max(n·h, 0)^(k_a)
        ndoth_pow = np.power(ndoth, ka)  # [H, W]
        shading_specular += falloff * ((ka[..., np.newaxis] + 2.0) / (2.0 * np.pi)) * ndoth_pow[..., np.newaxis]

    # Final intensity: I_p = k_d * S_d + k_s * S_s
    image = kd * shading_diffuse + ks * shading_specular

    return shading_diffuse, shading_specular, image


def render_torch(world_xyz, normal, kd, ks, ka, light_positions, light_intensities):
    """
    Differentiable Blinn-Phong rendering using PyTorch.

    Args and returns same as render_np, but with torch tensors.
    light_positions and light_intensities should require_grad for optimization.
    """
    import torch

    view_dir = -world_xyz
    view_norm = torch.linalg.norm(view_dir, dim=-1, keepdim=True)
    v = view_dir / torch.clamp(view_norm, min=1e-10)

    shading_diffuse = torch.zeros_like(world_xyz)
    shading_specular = torch.zeros_like(world_xyz)

    for i in range(light_positions.shape[0]):
        light_pos = light_positions[i]
        light_rgb = light_intensities[i]

        light_dir = light_pos - world_xyz
        dist_sq = torch.sum(light_dir ** 2, dim=-1, keepdim=True)
        dist_sq = torch.clamp(dist_sq, min=1e-10)

        l_norm = light_dir / torch.sqrt(dist_sq)

        h = l_norm + v
        h_norm = torch.linalg.norm(h, dim=-1, keepdim=True)
        h = h / torch.clamp(h_norm, min=1e-10)

        ndotl = torch.clamp(torch.sum(normal * l_norm, dim=-1), min=0.0)
        ndoth = torch.clamp(torch.sum(normal * h, dim=-1), min=0.0)

        falloff = light_rgb / dist_sq

        shading_diffuse = shading_diffuse + falloff * (1.0 / torch.pi) * ndotl.unsqueeze(-1)

        ndoth_pow = ndoth ** ka
        shading_specular = shading_specular + falloff * ((ka.unsqueeze(-1) + 2.0) / (2.0 * torch.pi)) * ndoth_pow.unsqueeze(-1)

    image = kd * shading_diffuse + ks * shading_specular
    return shading_diffuse, shading_specular, image
