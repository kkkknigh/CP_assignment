import os
import numpy as np
import cv2 as cv

# Camera matrix: maps world [X,Y,Z,1] to pixel [d*U, d*V, d]
CAMERA_MATRIX = np.array([
    [512.,   0., 512., 0.],
    [  0., 512., 512., 0.],
    [  0.,   0.,   1., 0.],
], dtype=np.float32)

RESOLUTION = 1024


def pixel_to_world(depth):
    """
    Convert pixel UV coordinates to 3D world XYZ.

    Args:
        depth: [H, W] depth map in meters (0.0 to 10.0)

    Returns:
        world_xyz: [H, W, 3] world coordinates
    """
    H, W = depth.shape
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    u = u.astype(np.float32)
    v = v.astype(np.float32)

    z = depth
    x = depth * (u - 512.0) / 512.0
    y = depth * (v - 512.0) / 512.0

    return np.stack([x, y, z], axis=-1)


def gamma_encode(linear):
    """Gamma encode: linear → sRGB (γ = 1/2.2)"""
    return np.clip(linear ** (1.0 / 2.2), 0.0, 1.0)


def gamma_decode(nonlinear):
    """Gamma decode: sRGB → linear (γ = 2.2)"""
    return nonlinear ** 2.2


def load_scene_maps(path):
    """
    Load all scene material maps with proper value mapping.

    Returns dict with keys: depth, normal, diffuse, specular, shininess
    """
    depth = cv.imread(os.path.join(path, 'input', 'depth.png'), cv.IMREAD_UNCHANGED)
    depth = depth.astype(np.float32) * 10.0 / 65535.0

    normal = cv.imread(os.path.join(path, 'input', 'normal.png'), cv.IMREAD_UNCHANGED)
    normal = normal.astype(np.float32) * 2.0 / 65535.0 - 1.0

    diffuse = cv.imread(os.path.join(path, 'input', 'diffuse.png'), cv.IMREAD_UNCHANGED)
    diffuse = diffuse.astype(np.float32) / 255.0

    specular = cv.imread(os.path.join(path, 'input', 'specular.png'), cv.IMREAD_UNCHANGED)
    specular = specular.astype(np.float32) / 255.0

    shininess = cv.imread(os.path.join(path, 'input', 'shininess.png'), cv.IMREAD_UNCHANGED)
    if shininess.ndim == 3:
        shininess = shininess[:, :, 0]
    shininess = shininess.astype(np.float32) * 100.0 / 255.0

    return {
        'depth': depth,
        'normal': normal,
        'diffuse': diffuse,
        'specular': specular,
        'shininess': shininess,
    }


def load_lights(filepath):
    """
    Load light parameters from a text file.

    Each line: X Y Z B G R

    Returns:
        light_position: [N, 3]
        light_intensity: [N, 3]
    """
    data = np.loadtxt(filepath)
    if data.ndim == 1:
        data = data[np.newaxis, :]
    light_position = data[:, :3].astype(np.float32)
    light_intensity = data[:, 3:].astype(np.float32)  # BGR order
    return light_position, light_intensity


def save_linear_image(filepath, linear_data):
    """Gamma encode + quantize + save PNG."""
    srgb = gamma_encode(linear_data)
    uint8_data = (srgb * 255.0).astype(np.uint8)
    cv.imwrite(filepath, uint8_data, [cv.IMWRITE_PNG_COMPRESSION, 0])


def save_lights(filepath, light_position, light_intensity):
    """
    Save light parameters to text file.

    Format: X Y Z B G R per line
    """
    combined = np.concatenate([light_position, light_intensity], axis=1)
    np.savetxt(filepath, combined, fmt='%.6f')
