"""基于预训练模型的光照推理与重建对比。"""
import os
import sys
import struct
import shutil
import subprocess
import numpy as np
import cv2 as cv

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
THIRD_PARTY = os.path.join(BASE, 'third_party')
REPO_DIR = os.path.join(THIRD_PARTY, 'InverseRenderingOfIndoorScene')
MODEL_DIR = os.path.join(THIRD_PARTY, 'models')
DATA_DIR = os.path.join(BASE, 'output', 'task3')
RESULT_DIR = os.path.join(DATA_DIR, 'results')
COMPARE_DIR = os.path.join(DATA_DIR, 'compare')

# 预训练模型使用的固定输入尺寸。
H, W = 240, 320

# Task 1 一共渲染 4 张图像，Task 3 逐张整理成第三方模型的测试场景。
TASK1_IDS = range(4)


def _bgr2rgb(arr):
    if arr.ndim == 3 and arr.shape[2] == 3:
        return arr[:, :, ::-1]
    return arr


def _read_u8(path):
    im = cv.imread(path, cv.IMREAD_UNCHANGED)
    if im is None:
        return None
    if im.ndim == 2:
        im = cv.cvtColor(im, cv.COLOR_GRAY2BGR)
    if im.dtype != np.uint8:
        im = np.clip(im, 0, 1)
        im = (im * 255.0).astype(np.uint8)
    return im


def prepare_data():
    """整理成预训练模型需要的输入格式"""
    sys.path.insert(0, os.path.join(BASE, 'code'))
    from utils import load_scene_maps, load_lights, pixel_to_world
    from cores.blinn_phong import render_np

    maps = load_scene_maps(BASE)

    for input_id in TASK1_IDS:
        scene = f'scene_{input_id}'
        d = os.path.join(DATA_DIR, 'main_xml', scene)
        os.makedirs(d, exist_ok=True)

        light_pos, light_intensity = load_lights(
            os.path.join(BASE, 'input', f'task1-{input_id}.txt'))
        world_xyz = pixel_to_world(maps['depth'])
        _, _, im_linear = render_np(world_xyz, maps['normal'], maps['diffuse'],
                                    maps['specular'], maps['shininess'],
                                    light_pos, light_intensity)
        im_resized = cv.resize(im_linear, (W, H), interpolation=cv.INTER_AREA)
        cv.imwrite(os.path.join(d, 'im_0.hdr'), im_resized)

        albedo = cv.resize(maps['diffuse'], (W, H), interpolation=cv.INTER_AREA)
        cv.imwrite(os.path.join(d, 'imbaseColor_0.png'),
                   _bgr2rgb((albedo * 255.0).astype(np.uint8)))

        normal = cv.resize(maps['normal'], (W, H), interpolation=cv.INTER_AREA)
        cv.imwrite(os.path.join(d, 'imnormal_0.png'),
                   _bgr2rgb(((normal + 1.0) * 127.5).astype(np.uint8)))

        shin = cv.resize(maps['shininess'], (W, H), interpolation=cv.INTER_AREA)
        rough = np.sqrt(2.0 / np.maximum(shin + 2.0, 1e-5))
        rough_norm = rough * 2.0 - 1.0
        rough_u8 = ((rough_norm + 1.0) * 127.5).astype(np.uint8)
        cv.imwrite(os.path.join(d, 'imroughness_0.png'),
                   cv.merge([rough_u8, rough_u8, rough_u8]))

        depth = cv.resize(maps['depth'], (W, H), interpolation=cv.INTER_AREA)
        with open(os.path.join(d, 'imdepth_0.dat'), 'wb') as f:
            f.write(struct.pack('i', H))
            f.write(struct.pack('i', W))
            f.write(depth.astype(np.float32).tobytes())

        cv.imwrite(os.path.join(d, 'immask_0.png'),
                   np.full((H, W, 3), 128, dtype=np.uint8))
        open(os.path.join(d, 'imenv_0.hdr'), 'w').close()

    with open(os.path.join(DATA_DIR, 'test.txt'), 'w') as f:
        for input_id in TASK1_IDS:
            f.write(f'scene_{input_id}\n')


def run_inference():
    """调用预训练模型做一次推理。"""
    if not os.path.isdir(REPO_DIR):
        sys.exit(f'Repo not found: {REPO_DIR}')
    if not os.path.isdir(MODEL_DIR):
        sys.exit(f'Models not found: {MODEL_DIR}')

    brdf_dir = os.path.join(MODEL_DIR, 'check_cascade0_w320_h240')
    light_dir = os.path.join(MODEL_DIR, 'check_cascadeLight0_sg12_offset1.0')
    for p in [brdf_dir, light_dir]:
        if not os.path.isdir(p):
            sys.exit(f'Missing model dir: {p}')

    cmd = [
        sys.executable, os.path.join(REPO_DIR, 'testLight.py'),
        '--cuda',
        '--dataRoot', DATA_DIR,
        '--experimentBRDF', brdf_dir,
        '--experiment', light_dir,
        '--cascadeLevel', '0',
        '--imHeight0', str(H),
        '--imWidth0', str(W),
        '--batchSize0', '1',
    ]
    subprocess.run(cmd, cwd=REPO_DIR, check=True)

    return light_dir.replace('check', 'test')


def collect_results(raw_result_dir):
    """把第三方脚本的输出集中到 task3 目录。"""
    os.makedirs(RESULT_DIR, exist_ok=True)
    if not os.path.isdir(raw_result_dir):
        return

    for name in os.listdir(raw_result_dir):
        src = os.path.join(raw_result_dir, name)
        dst = os.path.join(RESULT_DIR, name)
        if os.path.isfile(src):
            shutil.copy2(src, dst)


def make_compare_images():
    """生成 输入 / 重建 / 差异 的对比图。"""
    os.makedirs(COMPARE_DIR, exist_ok=True)

    for scene_id in TASK1_IDS:
        target_path = os.path.join(DATA_DIR, 'main_xml', f'scene_{scene_id}', 'im_0.hdr')
        target = cv.imread(target_path, cv.IMREAD_UNCHANGED)
        if target is None:
            continue
        target = cv.resize(target, (W, H), interpolation=cv.INTER_AREA)
        target = np.clip(target, 0, 1)
        target_u8 = (target ** (1.0 / 2.2) * 255.0).astype(np.uint8)

        rendered_path = os.path.join(RESULT_DIR, f'{scene_id + 1}_imRendered.png')
        rendered = _read_u8(rendered_path)
        if rendered is None:
            continue
        rendered = cv.resize(rendered, (W, H), interpolation=cv.INTER_AREA)

        diff = np.abs(target_u8.astype(np.int16) - rendered.astype(np.int16))
        diff = np.clip(diff * 4, 0, 255).astype(np.uint8)

        triplet = np.concatenate([target_u8, rendered, diff], axis=1)
        cv.imwrite(os.path.join(COMPARE_DIR, f'compare-{scene_id}.png'), triplet)


def print_summary():
    print('Task 3 finished.')
    print(f'Data:    {DATA_DIR}')
    print(f'Results: {RESULT_DIR}')
    print(f'Compare: {COMPARE_DIR}')
    print('Compare images are input / rendered / difference triplets.')


def main():
    """准备数据、推理、收集输出、画对比图。"""
    prepare_data()
    raw_result_dir = run_inference()
    collect_results(raw_result_dir)
    make_compare_images()
    print_summary()


if __name__ == '__main__':
    main()
