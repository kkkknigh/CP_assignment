"""光源参数优化"""
import numpy as np
import torch
from .blinn_phong import render_torch
from utils import pixel_to_world


def prepare_tensors(scene_maps, target_linear, device='cuda'):
    """场景参数准备"""
    def to_torch(arr):
        return torch.from_numpy(arr.astype(np.float32)).to(device)

    return {
        'world_xyz': to_torch(pixel_to_world(scene_maps['depth'])),
        'normal': to_torch(scene_maps['normal']),
        'kd': to_torch(scene_maps['diffuse']),
        'ks': to_torch(scene_maps['specular']),
        'ka': to_torch(scene_maps['shininess']),
        'target': to_torch(target_linear),
    }


def init_lights(strategy='uniform', num_lights=2, device='cuda'):
    """初始化 2 个点光源"""
    if strategy == 'uniform':
        pos = np.random.uniform(-3.0, 3.0, size=(num_lights, 3)).astype(np.float32)
        intensity = np.random.uniform(0.5, 4.0, size=(num_lights, 3)).astype(np.float32)
    elif strategy == 'gaussian':
        pos = np.random.normal(loc=0.0, scale=1.0, size=(num_lights, 3)).astype(np.float32)
        intensity = np.abs(np.random.normal(loc=2.0, scale=1.0, size=(num_lights, 3))).astype(np.float32)
    elif strategy == 'fixed':
        pos = np.array([[1.0, 0.0, 0.5], [-1.0, 1.0, 0.5]], dtype=np.float32)
        intensity = np.array([[2.0, 2.0, 2.0], [2.0, 2.0, 2.0]], dtype=np.float32)
    else:
        raise ValueError(f"Unknown initialization strategy: {strategy}")

    light_position = torch.nn.Parameter(torch.from_numpy(pos).to(device))
    light_intensity = torch.nn.Parameter(torch.from_numpy(intensity).to(device))
    return light_position, light_intensity


def create_optimizer(light_position, light_intensity, optimizer_name='adam', lr=0.05):
    """梯度求解器创建"""
    params = [light_position, light_intensity]
    if optimizer_name == 'adam':
        return torch.optim.Adam(params, lr=lr)
    if optimizer_name == 'sgd':
        return torch.optim.SGD(params, lr=lr)
    if optimizer_name == 'adagrad':
        return torch.optim.Adagrad(params, lr=lr)
    raise ValueError(f"Unknown optimizer: {optimizer_name}")


def create_loss(loss_type='l2'):
    """损失函数创建"""
    return torch.nn.L1Loss() if loss_type == 'l1' else torch.nn.MSELoss()


def render_current(tensors, light_position, light_intensity):
    """可导渲染"""
    return render_torch(
        tensors['world_xyz'],
        tensors['normal'],
        tensors['kd'],
        tensors['ks'],
        tensors['ka'],
        light_position,
        light_intensity,
    )


def compute_loss_backward(rendered, target, loss_fn):
    """计算损失并反传。"""
    loss = loss_fn(rendered, target)
    loss.backward()
    return loss


def optimize_light_step(optimizer, light_intensity):
    """更新光源参数。"""
    optimizer.step()
    with torch.no_grad():
        light_intensity.clamp_(min=1e-6)
