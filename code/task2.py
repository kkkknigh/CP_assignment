"""Task 2: Light source estimation via gradient-descent optimization."""
import os
import sys
import numpy as np
import cv2 as cv
from utils import load_scene_maps, gamma_decode, save_lights
from cores.optimization import estimate_lights, estimate_with_restarts


def main(path, input_id, display=True):
    # Load scene material maps
    maps = load_scene_maps(path)

    # Load target image and convert to linear space
    target_srgb = cv.imread(os.path.join(path, 'input', 'task2-%d.png' % input_id),
                            cv.IMREAD_UNCHANGED)
    target = target_srgb.astype(np.float32) / 255.0
    target_linear = gamma_decode(target)

    if display:
        cv.imshow('image_target', target_srgb)

    # Estimate light sources with multiple restarts to avoid local minima
    light_position, light_intensity, loss_history = estimate_with_restarts(
        maps, target_linear,
        num_restarts=10,
        num_lights=2,
        device='cuda',
        loss_type='l2',
        optimizer_name='adam',
        lr=0.05,
        iterations=2000,
        verbose=False,
    )

    print(f"Task 2-{input_id}: final loss = {loss_history[-1]:.6f}")

    # Save results (X Y Z B G R format)
    save_lights(os.path.join(path, 'output', 'task2', 'task2-%d.txt' % input_id),
                light_position, light_intensity)

    # Display scene info
    if display:
        cv.imshow('image_target', target_srgb)
        cv.imshow('depth', maps['depth'] * 0.1)
        cv.imshow('normal', maps['normal'] * 0.5 + 0.5)
        cv.imshow('diffuse', maps['diffuse'])
        cv.imshow('specular', maps['specular'])
        cv.imshow('shininess', maps['shininess'] * 0.01)
        cv.waitKey(0)


if __name__ == '__main__':
    base = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    display = '--no-display' not in sys.argv
    for input_id in range(4):
        main(base, input_id, display=display)
