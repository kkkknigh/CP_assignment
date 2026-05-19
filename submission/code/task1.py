"""图像级别渲染。"""
import os
from utils import load_scene_maps, load_lights, save_linear_image, pixel_to_world
from cores.blinn_phong import render_np


def step1_pixel_to_world(maps):
    # 1. 计算每个像素对应的三维世界坐标
    return pixel_to_world(maps['depth'])


def step2_render(maps, world_xyz, light_position, light_intensity):
    # 2. 根据 Blinn-Phong 反射模型计算渲染结果
    return render_np(
        world_xyz,
        maps['normal'],
        maps['diffuse'],
        maps['specular'],
        maps['shininess'],
        light_position,
        light_intensity,
    )


def step3_save(path, input_id, shading_diffuse, shading_specular, image):
    # 3. 进行 gamma 变换并保存
    save_linear_image(os.path.join(path, 'output', 'task1', 'task1-%d.png' % input_id), image)
    save_linear_image(os.path.join(path, 'output', 'task1', 'task1-shading-diffuse-%d.png' % input_id), shading_diffuse)
    save_linear_image(os.path.join(path, 'output', 'task1', 'task1-shading-specular-%d.png' % input_id), shading_specular)


def main(path, input_id):
    maps = load_scene_maps(path)
    light_position, light_intensity = load_lights(
        os.path.join(path, 'input', 'task1-%d.txt' % input_id))

    world_xyz = step1_pixel_to_world(maps)
    shading_diffuse, shading_specular, image = step2_render(
        maps, world_xyz, light_position, light_intensity)
    step3_save(path, input_id, shading_diffuse, shading_specular, image)


if __name__ == '__main__':
    base = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    for input_id in range(4):
        main(base, input_id)
