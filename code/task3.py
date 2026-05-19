"""
Task 3: Deep-learning-based light estimation (Li et al., CVPR 2020).

Quick start:
  python code/task3.py --prepare    # Convert task1 data to OpenRooms format
  python code/task3.py --inference  # Run pretrained model
  python code/task3.py --report     # Compare task2 vs task3 approaches

Prerequisites:
  - Models downloaded to third_party/models/
    URL: http://cseweb.ucsd.edu/~viscomp/projects/CVPR20InverseIndoor/models.zip
  - Repo cloned to third_party/InverseRenderingOfIndoorScene/
    (bundled with the assignment or: git clone https://github.com/lzqsd/InverseRenderingOfIndoorScene)
"""
import os
import sys
import struct
import subprocess
import numpy as np
import cv2 as cv

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
THIRD_PARTY = os.path.join(BASE, 'third_party')
REPO_DIR = os.path.join(THIRD_PARTY, 'InverseRenderingOfIndoorScene')
MODEL_DIR = os.path.join(THIRD_PARTY, 'models')
DATA_DIR = os.path.join(BASE, 'output', 'task3')
RESULT_DIR = os.path.join(DATA_DIR, 'results')

H, W = 240, 320  # model input resolution


# ── helpers ──────────────────────────────────────────────────────────

def _bgr2rgb(arr):
    """cv2.imread loads BGR; PIL reads RGB.  Convert before saving PNGs."""
    if arr.ndim == 3 and arr.shape[2] == 3:
        return arr[:, :, ::-1]
    return arr


# ── sub-commands ─────────────────────────────────────────────────────

def cmd_prepare():
    """Build the OpenRooms-format directory tree from our task1 assets.

    The Li et al. dataLoader (dataLoader.py) expects:
        dataRoot/
          test.txt
          main_xml/
            {scene}/
              im_0.hdr           ← rendered image  (cv2.imread, BGR)
              imbaseColor_0.png   ← albedo          (PIL, RGB)
              imnormal_0.png      ← normal          (PIL, RGB)
              imroughness_0.png   ← roughness       (PIL, RGB, single-ch repeated)
              imdepth_0.dat       ← depth [binary float32 header + data]
              immask_0.png        ← segmentation    (PIL, RGB)
              imenv_0.hdr         ← envmap (dummy – loader returns zeros)
    """
    sys.path.insert(0, os.path.join(BASE, 'code'))
    from utils import load_scene_maps, load_lights, pixel_to_world
    from cores.blinn_phong import render_np

    maps = load_scene_maps(BASE)

    for input_id in range(4):
        scene = f'scene_{input_id}'
        d = os.path.join(DATA_DIR, 'main_xml', scene)
        os.makedirs(d, exist_ok=True)

        # — 1.  Rendered image → im_0.hdr  (linear, BGR, 320×240) —
        light_pos, light_intensity = load_lights(
            os.path.join(BASE, 'input', f'task1-{input_id}.txt'))
        world_xyz = pixel_to_world(maps['depth'])
        _, _, im_linear = render_np(world_xyz, maps['normal'], maps['diffuse'],
                                    maps['specular'], maps['shininess'],
                                    light_pos, light_intensity)
        im_resized = cv.resize(im_linear, (W, H), interpolation=cv.INTER_AREA)
        # im_linear is BGR (cv2.imread source) → keep BGR for cv2.imwrite → cv2.imread roundtrip
        cv.imwrite(os.path.join(d, 'im_0.hdr'), im_resized)

        # — 2.  Albedo → imbaseColor_0.png  (PIL reads RGB) —
        albedo = cv.resize(maps['diffuse'], (W, H), interpolation=cv.INTER_AREA)
        # maps['diffuse'] ∈ [0,1] BGR.  loader does (im-127.5)/127.5 → [-1,1]
        albedo_u8 = (albedo * 255.0).astype(np.uint8)
        cv.imwrite(os.path.join(d, 'imbaseColor_0.png'), _bgr2rgb(albedo_u8))

        # — 3.  Normal → imnormal_0.png  (PIL reads RGB) —
        normal = cv.resize(maps['normal'], (W, H), interpolation=cv.INTER_AREA)
        # maps['normal'] ∈ [-1,1] BGR
        normal_u8 = ((normal + 1.0) * 127.5).astype(np.uint8)
        cv.imwrite(os.path.join(d, 'imnormal_0.png'), _bgr2rgb(normal_u8))

        # — 4.  Roughness → imroughness_0.png  (single-ch, repeated to 3ch for save) —
        shin = cv.resize(maps['shininess'], (W, H), interpolation=cv.INTER_AREA)
        # Convert shininess [0,100] → roughness ∈ [0,1], then map to [-1,1]
        rough = np.sqrt(2.0 / np.maximum(shin + 2.0, 1e-5))
        rough_norm = rough * 2.0 - 1.0  # → [-1, 1]
        rough_u8 = ((rough_norm + 1.0) * 127.5).astype(np.uint8)
        # loader expects 3-ch; store single channel ×3
        rough_3ch = cv.merge([rough_u8, rough_u8, rough_u8])
        cv.imwrite(os.path.join(d, 'imroughness_0.png'), rough_3ch)

        # — 5.  Depth → imdepth_0.dat  [height, width, float32…] —
        depth = cv.resize(maps['depth'], (W, H), interpolation=cv.INTER_AREA)
        with open(os.path.join(d, 'imdepth_0.dat'), 'wb') as f:
            f.write(struct.pack('i', H))
            f.write(struct.pack('i', W))
            f.write(depth.astype(np.float32).tobytes())

        # — 6.  Segmentation → immask_0.png  (255 = object, loader → segObj=1) —
        seg = np.full((H, W, 3), 128, dtype=np.uint8)
        cv.imwrite(os.path.join(d, 'immask_0.png'), seg)

        # — 7.  Dummy envmap → imenv_0.hdr  (tiny file → cv2.imread fails → zeros) —
        open(os.path.join(d, 'imenv_0.hdr'), 'w').close()

    # — test.txt —
    with open(os.path.join(DATA_DIR, 'test.txt'), 'w') as f:
        for input_id in range(4):
            f.write(f'scene_{input_id}\n')

    print(f'Data prepared in {DATA_DIR}/main_xml/scene_0..3')


def cmd_inference():
    """Run testLight.py from the cloned repo."""
    if not os.path.isdir(REPO_DIR):
        sys.exit(f'Repo not found: {REPO_DIR}')
    if not os.path.isdir(MODEL_DIR):
        sys.exit(f'Models not found: {MODEL_DIR}\n'
                 f'  Download: http://cseweb.ucsd.edu/~viscomp/projects/CVPR20InverseIndoor/models.zip\n'
                 f'  Unzip to: {MODEL_DIR}')

    os.makedirs(RESULT_DIR, exist_ok=True)

    brdf_dir = os.path.join(MODEL_DIR, 'check_cascade0_w320_h240')
    light_dir = os.path.join(MODEL_DIR, 'check_cascadeLight0_sg12_offset1.0')

    for p in [brdf_dir, light_dir]:
        if not os.path.isdir(p):
            # try auto-discovery
            import glob as _g
            candidates = _g.glob(os.path.join(MODEL_DIR, 'check_*'))
            print(f'Available model dirs: {candidates}')
            sys.exit(f'Missing: {p}')

    cmd = [
        sys.executable, os.path.join(REPO_DIR, 'testLight.py'),
        '--cuda',
        '--dataRoot', DATA_DIR,
        '--experimentBRDF', brdf_dir,
        '--experiment', light_dir,
        '--testRoot', RESULT_DIR,
        '--cascadeLevel', '0',
        '--imHeight0', str(H), '--imWidth0', str(W),
        '--batchSize0', '1',
    ]
    print('Running:', ' '.join(cmd))
    subprocess.run(cmd, cwd=REPO_DIR)
    print(f'Done. Results in {RESULT_DIR}')


def cmd_report():
    """Compare the two lighting estimation approaches."""
    print('=' * 60)
    print('Comparison: Optimization (Task 2) vs Deep Learning (Task 3)')
    print('=' * 60)

    print(f'\n{"":20}  {"Task 2 (Optimization)":>25}  {"Task 3 (Deep Learning)":>25}')
    print('-' * 76)
    for label, t2, t3 in [
        ('Lighting rep.',    '2 point lights\n                    12 scalars (pos+RGB)',
                             'Spherical Gaussians\n                    12 lobes, envmap (8x16)'),
        ('Solver',           'Gradient descent\n                    (Adam, 2000 iters)',
                             'Single forward pass\n                    (pretrained CNN)'),
        ('Assumptions',      'Known geometry,\n                    materials, camera',
                             'Learned prior from\n                    synthetic indoor data'),
        ('Per-scene cost',   '~2000 iterations\n                    (GPU: ~30s/scene)',
                             '1 forward pass\n                    (GPU: <1s)'),
        ('Output quality',   'Near-perfect (loss~0)\n                    when assumptions hold',
                             'Limited by envmap\n                    resolution & model bias'),
        ('Cast shadows',     'No (no visibility test)',
                             'Learned implicitly'),
        ('Generalizes to',   'No — needs full scene\n                    re-optimization',
                             'Yes — handles novel\n                    scenes in one pass'),
        ('Local minima',     'Yes (needs restarts)',
                             'No (deterministic)'),
        ('Interpretability', 'High (physical model)',
                             'Low (black-box CNN)'),
    ]:
        print(f'  {label:<18}  {t2:<25}  {t3:<25}')

    print('\n' + '=' * 60)
    print('Task 2 estimated lights:')
    for input_id in range(4):
        fpath = os.path.join(BASE, 'output', 'task2', f'task2-{input_id}.txt')
        if os.path.isfile(fpath):
            d = np.loadtxt(fpath)
            print(f'  Scene {input_id}:')
            for i, row in enumerate(d):
                print(f'    L{i}: pos=({row[0]:.3f},{row[1]:.3f},{row[2]:.3f})  '
                      f'BGR=({row[3]:.3f},{row[4]:.3f},{row[5]:.3f})')

    print(f'\nTask 3 results: {RESULT_DIR}')
    print('\nKey insight: Task 2 uses sparse point lights (compact, physically intuitive)')
    print('while Task 3 uses dense envmap/SG (complex lighting, less interpretable).')
    print('When geometry and materials are known, optimization (Task 2) is more accurate.')
    print('Deep learning (Task 3) generalises to new scenes in a single forward pass.')


if __name__ == '__main__':
    if '--prepare' in sys.argv:
        cmd_prepare()
    elif '--inference' in sys.argv:
        cmd_inference()
    elif '--report' in sys.argv:
        cmd_report()
    else:
        print(__doc__)
        print('Usage:')
        print('  python code/task3.py --prepare   # Convert data to OpenRooms format')
        print('  python code/task3.py --inference # Run pretrained model')
        print('  python code/task3.py --report    # Compare & analyse')
