"""光源估计。"""
import os
import numpy as np
import cv2 as cv
from utils import load_scene_maps, gamma_decode, gamma_encode, save_lights
from cores.optimization import (prepare_tensors, init_lights, create_optimizer,
                                create_loss, render_current,
                                compute_loss_backward, optimize_light_step)
from cores.blinn_phong import render_np


def save_compare_image(path, input_id, maps, light_position, light_intensity, device):
    compare_dir = os.path.join(path, 'output', 'task2', 'task2_compare')
    os.makedirs(compare_dir, exist_ok=True)

    target_srgb = cv.imread(os.path.join(path, 'input', 'task2-%d.png' % input_id),
                            cv.IMREAD_UNCHANGED)
    target = target_srgb.astype(np.float32) / 255.0
    target_linear = gamma_decode(target)
    tensors = prepare_tensors(maps, target_linear, device)

    _, _, rendered_linear = render_np(
        tensors['world_xyz'].cpu().numpy(),
        tensors['normal'].cpu().numpy(),
        tensors['kd'].cpu().numpy(),
        tensors['ks'].cpu().numpy(),
        tensors['ka'].cpu().numpy(),
        light_position,
        light_intensity,
    )
    rendered_srgb = (gamma_encode(rendered_linear) * 255.0).astype(np.uint8)

    diff = np.abs(target_srgb.astype(np.int16) - rendered_srgb.astype(np.int16))
    diff = np.clip(diff * 4, 0, 255).astype(np.uint8)
    triplet = np.concatenate([target_srgb, rendered_srgb, diff], axis=1)
    cv.imwrite(os.path.join(compare_dir, 'compare-%d.png' % input_id), triplet)


def main(path, input_id):
    device = 'cuda'
    maps = load_scene_maps(path)

    target_srgb = cv.imread(os.path.join(path, 'input', 'task2-%d.png' % input_id),
                            cv.IMREAD_UNCHANGED)
    target = target_srgb.astype(np.float32) / 255.0

    # 1. 使用 gamma = 2.2 转到线性空间
    target_linear = gamma_decode(target)
    tensors = prepare_tensors(maps, target_linear, device)

    best_loss = float('inf')
    best_result = None

    for restart_id in range(10):
        init_strategy = ['uniform', 'gaussian'][restart_id % 2]

        # 2. 初始化 2 个点光源
        light_position, light_intensity = init_lights(init_strategy, 2, device)

        optimizer = create_optimizer(light_position, light_intensity, 'adam', lr=0.05)
        loss_fn = create_loss('l2')
        loss_history = []

        for _ in range(2000):
            optimizer.zero_grad()

            # 3. 可导渲染
            _, _, rendered = render_current(tensors, light_position, light_intensity)

            # 4. 计算损失并反传
            loss = compute_loss_backward(rendered, tensors['target'], loss_fn)

            # 5. 优化光源参数
            optimize_light_step(optimizer, light_intensity)

            loss_history.append(loss.item())

        final_loss = loss_history[-1]
        if final_loss < best_loss:
            best_loss = final_loss
            best_result = (
                light_position.detach().cpu().numpy().copy(),
                light_intensity.detach().cpu().numpy().copy(),
                loss_history,
            )

    light_position, light_intensity, loss_history = best_result
    print(f"Task 2-{input_id}: final loss = {loss_history[-1]:.6f}")

    # 6. 保存结果
    save_lights(os.path.join(path, 'output', 'task2', 'task2-%d.txt' % input_id),
                light_position, light_intensity)
    save_compare_image(path, input_id, maps, light_position, light_intensity, device)


if __name__ == '__main__':
    base = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    for input_id in range(4):
        main(base, input_id)
