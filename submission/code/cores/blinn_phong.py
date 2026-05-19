"""Blinn-Phong 反射模型。"""
import numpy as np


def render_np(world_xyz, normal, kd, ks, ka, light_positions, light_intensities):
    """NumPy 实现图像渲染"""
    # 视线方向
    view_dir = -world_xyz
    view_norm = np.linalg.norm(view_dir, axis=-1, keepdims=True)
    view_norm = np.maximum(view_norm, 1e-10)
    v = view_dir / view_norm

    shading_diffuse = np.zeros_like(world_xyz)
    shading_specular = np.zeros_like(world_xyz)

    for light_pos, light_rgb in zip(light_positions, light_intensities):
        # 光源方向和距离
        light_dir = light_pos - world_xyz
        dist_sq = np.sum(light_dir ** 2, axis=-1, keepdims=True)
        dist_sq = np.maximum(dist_sq, 1e-10)
        dist = np.sqrt(dist_sq).squeeze(-1)
        l_norm = light_dir / dist[..., np.newaxis]

        # 半程向量
        h = l_norm + v
        h_norm = np.linalg.norm(h, axis=-1, keepdims=True)
        h_norm = np.maximum(h_norm, 1e-10)
        h = h / h_norm

        # 漫反射和镜面反射项
        ndotl = np.maximum(np.sum(normal * l_norm, axis=-1), 0.0)
        ndoth = np.maximum(np.sum(normal * h, axis=-1), 0.0)

        falloff = light_rgb / dist_sq
        shading_diffuse += falloff * (1.0 / np.pi) * ndotl[..., np.newaxis]
        ndoth_pow = np.power(ndoth, ka)
        shading_specular += falloff * ((ka[..., np.newaxis] + 2.0) / (2.0 * np.pi)) * ndoth_pow[..., np.newaxis]

    image = kd * shading_diffuse + ks * shading_specular
    return shading_diffuse, shading_specular, image


def render_torch(world_xyz, normal, kd, ks, ka, light_positions, light_intensities):
    """PyTorch ，可导图像渲染"""
    import torch

    # 视线方向
    view_dir = -world_xyz
    view_norm = torch.linalg.norm(view_dir, dim=-1, keepdim=True)
    v = view_dir / torch.clamp(view_norm, min=1e-10)

    shading_diffuse = torch.zeros_like(world_xyz)
    shading_specular = torch.zeros_like(world_xyz)

    for i in range(light_positions.shape[0]):
        light_pos = light_positions[i]
        light_rgb = light_intensities[i]

        # 光源方向和距离
        light_dir = light_pos - world_xyz
        dist_sq = torch.sum(light_dir ** 2, dim=-1, keepdim=True)
        dist_sq = torch.clamp(dist_sq, min=1e-10)

        l_norm = light_dir / torch.sqrt(dist_sq)

        # 半程向量
        h = l_norm + v
        h_norm = torch.linalg.norm(h, dim=-1, keepdim=True)
        h = h / torch.clamp(h_norm, min=1e-10)

        # 漫反射和镜面反射项
        ndotl = torch.clamp(torch.sum(normal * l_norm, dim=-1), min=0.0)
        ndoth = torch.clamp(torch.sum(normal * h, dim=-1), min=0.0)

        falloff = light_rgb / dist_sq
        shading_diffuse = shading_diffuse + falloff * (1.0 / torch.pi) * ndotl.unsqueeze(-1)
        ndoth_pow = ndoth ** ka
        shading_specular = shading_specular + falloff * ((ka.unsqueeze(-1) + 2.0) / (2.0 * torch.pi)) * ndoth_pow.unsqueeze(-1)

    image = kd * shading_diffuse + ks * shading_specular
    return shading_diffuse, shading_specular, image
