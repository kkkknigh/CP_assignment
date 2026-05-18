"""Task 1: Image-level rendering using Blinn-Phong reflection model."""
import os
import sys
import cv2 as cv
from utils import (load_scene_maps, load_lights, save_linear_image,
                    pixel_to_world, gamma_encode)
from cores.blinn_phong import render_np


def main(path, input_id, display=True):
    # Load scene material maps
    maps = load_scene_maps(path)

    # Load light parameters (X Y Z B G R)
    light_position, light_intensity = load_lights(
        os.path.join(path, 'input', 'task1-%d.txt' % input_id))

    # Pixel UV → world XYZ
    world_xyz = pixel_to_world(maps['depth'])

    # Blinn-Phong rendering (linear space)
    shading_diffuse, shading_specular, image = render_np(
        world_xyz,
        maps['normal'],
        maps['diffuse'],
        maps['specular'],
        maps['shininess'],
        light_position,
        light_intensity,
    )

    # Gamma encode and save
    save_linear_image(os.path.join(path, 'output', 'task1', 'task1-%d.png' % input_id), image)
    save_linear_image(os.path.join(path, 'output', 'task1', 'task1-shading-diffuse-%d.png' % input_id), shading_diffuse)
    save_linear_image(os.path.join(path, 'output', 'task1', 'task1-shading-specular-%d.png' % input_id), shading_specular)

    # Display
    if display:
        srgb = gamma_encode(image)
        cv.imshow('image', srgb)
        cv.imshow('shading_diffuse', gamma_encode(shading_diffuse))
        cv.imshow('shading_specular', gamma_encode(shading_specular))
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
