import os
import numpy as np
import cv2 as cv

CAMERA_MATRIX = np.array([
    [512.,   0., 512., 0.],
    [  0., 512., 512., 0.],
    [  0.,   0.,   1., 0.],
], dtype=np.float32)

RESOLUTION = 1024


def pixel_to_world(depth):
    """计算每个像素对应的三维世界坐标"""
    H, W = depth.shape

    # 生成像素坐标 U、V
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    u = u.astype(np.float32)
    v = v.astype(np.float32)

    # 根据相机矩阵反投影到 X、Y、Z
    z = depth
    x = depth * (u - 512.0) / 512.0
    y = depth * (v - 512.0) / 512.0

    return np.stack([x, y, z], axis=-1)


def gamma_encode(linear):
    """使用 gamma=1/2.2 转为RGB图像"""
    return np.clip(linear ** (1.0 / 2.2), 0.0, 1.0)


def gamma_decode(nonlinear):
    """使用 gamma=2.2 转为线性空间"""
    return nonlinear ** 2.2


def load_scene_maps(path):
    """读取场景参数图"""
    # 深度图：[0,65535] -> [0,10] m
    depth = cv.imread(os.path.join(path, 'input', 'depth.png'), cv.IMREAD_UNCHANGED)
    depth = depth.astype(np.float32) * 10.0 / 65535.0

    # 法线图：[0,65535] -> [-1,1]
    normal = cv.imread(os.path.join(path, 'input', 'normal.png'), cv.IMREAD_UNCHANGED)
    normal = normal.astype(np.float32) * 2.0 / 65535.0 - 1.0

    # 漫反射率图：[0,255] -> [0,1]
    diffuse = cv.imread(os.path.join(path, 'input', 'diffuse.png'), cv.IMREAD_UNCHANGED)
    diffuse = diffuse.astype(np.float32) / 255.0

    # 镜面反射率图：[0,255] -> [0,1]
    specular = cv.imread(os.path.join(path, 'input', 'specular.png'), cv.IMREAD_UNCHANGED)
    specular = specular.astype(np.float32) / 255.0

    # 光滑度图：[0,255] -> [0,100]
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
    """读取光源 XYZ 位置和 BGR 发光强度"""
    data = np.loadtxt(filepath)
    if data.ndim == 1:
        data = data[np.newaxis, :]
    light_position = data[:, :3].astype(np.float32)
    light_intensity = data[:, 3:].astype(np.float32)
    return light_position, light_intensity


def save_linear_image(filepath, linear_data):
    """gamma 编码、量化并保存 PNG。"""
    srgb = gamma_encode(linear_data)
    uint8_data = (srgb * 255.0).astype(np.uint8)
    cv.imwrite(filepath, uint8_data, [cv.IMWRITE_PNG_COMPRESSION, 0])


def save_lights(filepath, light_position, light_intensity):
    """保存光源参数。"""
    combined = np.concatenate([light_position, light_intensity], axis=1)
    np.savetxt(filepath, combined, fmt='%.6f')
