"""
Light source estimation via gradient-descent optimization (Task 2).
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
from .blinn_phong import render_torch
from utils import pixel_to_world


def init_lights(strategy='uniform', num_lights=2, device='cuda'):
    """
    Initialize light source parameters.

    Strategies:
        'uniform':  uniform random in a reasonable box
        'gaussian': Gaussian with mean at room center
        'fixed':    fixed plausible starting values

    Returns:
        light_position:  torch.nn.Parameter [N, 3]
        light_intensity: torch.nn.Parameter [N, 3]
    """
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


def estimate_lights(scene_maps, target_linear, num_lights=2, device='cuda',
                    init_strategy='uniform', loss_type='l2',
                    optimizer_name='adam', lr=0.05, iterations=2000,
                    verbose=True):
    """
    Estimate light source parameters from a target image.

    Args:
        scene_maps:    dict with 'depth', 'normal', 'diffuse', 'specular', 'shininess' (numpy arrays)
        target_linear: [H, W, 3] target image in linear space (numpy)
        num_lights:    number of light sources (default 2)
        device:        'cpu' or 'cuda'
        init_strategy: 'uniform', 'gaussian', or 'fixed'
        loss_type:     'l1' or 'l2'
        optimizer_name:'adam' or 'sgd'
        lr:            learning rate
        iterations:    number of optimization steps

    Returns:
        light_position:  [N, 3] numpy array
        light_intensity: [N, 3] numpy array
        loss_history:    list of loss values
    """
    # Convert scene maps to torch tensors (fixed, no grad needed)
    def to_torch(arr):
        return torch.from_numpy(arr.astype(np.float32)).to(device)

    world_xyz_np = pixel_to_world(scene_maps['depth'])
    world_xyz = to_torch(world_xyz_np)
    normal = to_torch(scene_maps['normal'])
    kd = to_torch(scene_maps['diffuse'])
    ks = to_torch(scene_maps['specular'])
    ka = to_torch(scene_maps['shininess'])
    target = to_torch(target_linear)

    # Initialize light parameters
    light_position, light_intensity = init_lights(init_strategy, num_lights, device)

    # Optimizer
    params = [light_position, light_intensity]
    if optimizer_name == 'adam':
        optimizer = torch.optim.Adam(params, lr=lr)
    elif optimizer_name == 'sgd':
        optimizer = torch.optim.SGD(params, lr=lr)
    elif optimizer_name == 'adagrad':
        optimizer = torch.optim.Adagrad(params, lr=lr)
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_name}")

    loss_fn = torch.nn.L1Loss() if loss_type == 'l1' else torch.nn.MSELoss()

    loss_history = []
    best_loss = float('inf')
    best_params = None

    for step in range(iterations):
        optimizer.zero_grad()

        _, _, rendered = render_torch(world_xyz, normal, kd, ks, ka,
                                      light_position, light_intensity)

        loss = loss_fn(rendered, target)
        loss.backward()
        optimizer.step()

        # Clamp intensity to be positive (physical constraint)
        with torch.no_grad():
            light_intensity.clamp_(min=1e-6)

        loss_val = loss.item()
        loss_history.append(loss_val)

        if loss_val < best_loss:
            best_loss = loss_val
            best_params = (light_position.detach().cpu().numpy().copy(),
                           light_intensity.detach().cpu().numpy().copy())

        if verbose and (step % 200 == 0 or step == iterations - 1):
            print(f"    step {step:5d}  loss={loss_val:.6f}  best={best_loss:.6f}")

    return best_params[0], best_params[1], loss_history


def estimate_with_restarts(scene_maps, target_linear, num_restarts=5, **kwargs):
    """
    Try multiple random initializations, keep the best result.
    """
    best_loss = float('inf')
    best_result = None

    for i in range(num_restarts):
        # Cycle through strategies
        strategies = ['uniform', 'gaussian']
        kwargs_copy = kwargs.copy()
        kwargs_copy['init_strategy'] = strategies[i % len(strategies)]

        pos, intensity, history = estimate_lights(scene_maps, target_linear, **kwargs_copy)
        final_loss = history[-1]

        if final_loss < best_loss:
            best_loss = final_loss
            best_result = (pos, intensity, history)

    return best_result
