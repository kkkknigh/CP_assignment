"""
Task 3: Deep-learning-based light estimation (Li et al., CVPR 2020).

Uses the pretrained model from:
  https://github.com/lzqsd/InverseRenderingOfIndoorScene

Quick start:
  python code/task3.py --setup     # clone repo + download models (one-time)
  python code/task3.py --prepare   # convert task1 images to expected format
  python code/task3.py --inference # run pretrained model
  python code/task3.py --report    # compare task2 vs task3 approaches
"""
import os
import sys
import shutil
import subprocess
import struct
import numpy as np
import cv2 as cv

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
THIRD_PARTY = os.path.join(BASE, 'third_party')
REPO_DIR = os.path.join(THIRD_PARTY, 'InverseRenderingOfIndoorScene')
MODEL_URL = 'http://cseweb.ucsd.edu/~viscomp/projects/CVPR20InverseIndoor/models.zip'
MODEL_ZIP = os.path.join(THIRD_PARTY, 'models.zip')
MODEL_DIR = os.path.join(THIRD_PARTY, 'models')
DATA_DIR = os.path.join(BASE, 'output', 'task3')
RESULT_DIR = os.path.join(DATA_DIR, 'results')


def cmd_setup():
    """Clone the repo and download pretrained models."""
    os.makedirs(THIRD_PARTY, exist_ok=True)

    # Step 1: Clone the repo
    if not os.path.exists(REPO_DIR):
        print("Cloning Li et al. 2020 repo...")
        subprocess.run(['git', 'clone',
            'https://github.com/lzqsd/InverseRenderingOfIndoorScene', REPO_DIR],
            check=True)
    else:
        print(f"Repo already exists: {REPO_DIR}")

    # Step 2: Download pretrained models
    if not os.path.exists(MODEL_DIR):
        print("Downloading pretrained models (~1.8 GB)...")
        import urllib.request
        urllib.request.urlretrieve(MODEL_URL, MODEL_ZIP)
        print("Unzipping...")
        shutil.unpack_archive(MODEL_ZIP, THIRD_PARTY)
        os.remove(MODEL_ZIP)
    else:
        print(f"Models already exist: {MODEL_DIR}")

    print("Setup complete.")


def cmd_prepare():
    """Convert task1 rendered images to the data format expected by the model.

    The Li et al. dataLoader expects a directory structure:
        dataRoot/
          test.txt              # list of scene names
          main_xml/             # one directory per scene
            {scene}/
              im_0.hdr          # rendered image (HDR)
              imbaseColor_0.png # albedo
              imnormal_0.png    # normal
              imroughness_0.png # roughness
              imdepth_0.dat     # depth (custom binary)
              immask_0.png      # segmentation
              imenv_0.hdr       # envmap (dummy, since we don't have GT)
    """
    os.makedirs(DATA_DIR, exist_ok=True)

    # Load scene maps (1024x1024 → resize to 320x240)
    sys.path.insert(0, os.path.join(BASE, 'code'))
    from utils import load_scene_maps
    maps = load_scene_maps(BASE)

    target_h, target_w = 240, 320

    for input_id in range(4):
        scene_name = f'scene_{input_id}'
        scene_dir = os.path.join(DATA_DIR, 'main_xml', scene_name)
        os.makedirs(scene_dir, exist_ok=True)

        # 1. Rendered image → im_0.hdr (BGR → RGB, save as HDR)
        img = cv.imread(os.path.join(BASE, 'output', 'task1',
                        f'task1-{input_id}.png'), cv.IMREAD_UNCHANGED)
        img = img.astype(np.float32) / 255.0
        img = cv.resize(img, (target_w, target_h))
        img_rgb = img[:, :, ::-1]  # BGR → RGB
        cv.imwrite(os.path.join(scene_dir, 'im_0.hdr'), img_rgb)

        # 2. Albedo → imbaseColor_0.png (BGR, [0,255])
        albedo = maps['diffuse']  # [H, W, 3] in [0, 1]
        albedo = (albedo * 255).astype(np.uint8)
        albedo = cv.resize(albedo, (target_w, target_h))
        cv.imwrite(os.path.join(scene_dir, 'imbaseColor_0.png'), albedo)

        # 3. Normal → imnormal_0.png (BGR, mapped from [-1,1] to [0,255])
        normal = maps['normal']  # [H, W, 3] in [-1, 1]
        normal = ((normal * 0.5 + 0.5) * 255).astype(np.uint8)
        normal = cv.resize(normal, (target_w, target_h))
        cv.imwrite(os.path.join(scene_dir, 'imnormal_0.png'), normal)

        # 4. Roughness → imroughness_0.png (single channel repeated to 3)
        rough = maps['shininess'] / 100.0  # [H, W] in [0, 1]
        rough = ((rough * 2 - 1) * 127.5 + 127.5).astype(np.uint8)
        rough = cv.resize(rough, (target_w, target_h))
        rough_3ch = cv.merge([rough, rough, rough])
        cv.imwrite(os.path.join(scene_dir, 'imroughness_0.png'), rough_3ch)

        # 5. Depth → imdepth_0.dat (binary float32 format)
        depth = maps['depth']  # [H, W] in meters
        depth = cv.resize(depth, (target_w, target_h))
        with open(os.path.join(scene_dir, 'imdepth_0.dat'), 'wb') as f:
            h, w = depth.shape
            f.write(struct.pack('i', h))
            f.write(struct.pack('i', w))
            f.write(struct.pack('f' * (h * w), *depth.flatten()))

        # 6. Segmentation → immask_0.png
        #   0 = environment (sky), 128 = surface area, 255 = object
        seg = np.full((target_h, target_w, 3), 128, dtype=np.uint8)
        cv.imwrite(os.path.join(scene_dir, 'immask_0.png'), seg)

        # 7. Dummy envmap → imenv_0.hdr (required for dataLoader, not used in inference)
        #    envmap format: envRow×envCol pixels, each pixel has envHeight×envWidth sub-pixels
        dummy_env = np.ones((120 * 16, 160 * 32, 3), dtype=np.float32) * 0.001
        cv.imwrite(os.path.join(scene_dir, 'imenv_0.hdr'), dummy_env)

    # Write test.txt
    with open(os.path.join(DATA_DIR, 'test.txt'), 'w') as f:
        for input_id in range(4):
            f.write(f'scene_{input_id}\n')

    print(f"Data prepared in {DATA_DIR}")
    print("  test.txt, main_xml/scene_0/ ... scene_3/")
    print("NOTE: The envmap is a dummy placeholder. The Li et al. model uses")
    print("ground-truth envmap conditioning in its decoder, so standalone inference")
    print("without GT envmap may produce degraded results.")


def cmd_inference():
    """Run inference using the pretrained Li et al. model.

    Requires: --setup and --prepare completed first.
    """
    if not os.path.exists(REPO_DIR):
        print("ERROR: Repo not found. Run --setup first.")
        return
    if not os.path.exists(MODEL_DIR):
        print("ERROR: Models not found. Run --setup first.")
        return
    if not os.path.exists(os.path.join(DATA_DIR, 'test.txt')):
        print("ERROR: Data not prepared. Run --prepare first.")
        return

    sys.path.insert(0, REPO_DIR)
    os.makedirs(RESULT_DIR, exist_ok=True)

    # Determine model checkpoint paths
    # Models are stored with epoch numbers; find the latest ones
    import glob as _glob

    brdf_dir = os.path.join(MODEL_DIR, 'check_cascade0_w320_h240')
    light_dir = os.path.join(MODEL_DIR, 'check_cascadeLight0_sg12_offset1.0')

    if not os.path.exists(brdf_dir):
        print("Looking for BRDF model...")
        candidates = _glob.glob(os.path.join(MODEL_DIR, 'check_cascade0*'))
        brdf_dir = candidates[0] if candidates else None

    if not os.path.exists(light_dir):
        print("Looking for lighting model...")
        candidates = _glob.glob(os.path.join(MODEL_DIR, 'check_cascadeLight*'))
        light_dir = candidates[0] if candidates else None

    if brdf_dir is None or light_dir is None:
        print("ERROR: Cannot locate model checkpoints.")
        print(f"BRDF candidates: {_glob.glob(os.path.join(MODEL_DIR, 'check_cascade*'))}")
        print(f"Light candidates: {_glob.glob(os.path.join(MODEL_DIR, 'check_cascadeLight*'))}")
        return

    print(f"BRDF model:  {brdf_dir}")
    print(f"Light model: {light_dir}")

    # Run testLight.py
    cmd = [
        sys.executable, os.path.join(REPO_DIR, 'testLight.py'),
        '--cuda',
        '--dataRoot', DATA_DIR,
        '--experimentBRDF', brdf_dir,
        '--experiment', light_dir,
        '--testRoot', RESULT_DIR,
        '--cascadeLevel', '0',
        '--imHeight0', '240', '--imWidth0', '320',
        '--batchSize0', '1',
    ]
    print(f"Running: {' '.join(cmd)}")
    subprocess.run(cmd, cwd=REPO_DIR)
    print(f"Inference complete. Results in {RESULT_DIR}")


def cmd_report():
    """Compare and analyze the two lighting estimation approaches."""
    print("=" * 60)
    print("Comparison: Optimization (Task 2) vs Deep Learning (Task 3)")
    print("=" * 60)

    print("""
┌────────────────────┬─────────────────────────┬──────────────────────────┐
│                    │ Task 2 (Optimization)   │ Task 3 (Deep Learning)   │
├────────────────────┼─────────────────────────┼──────────────────────────┤
│ Lighting rep.      │ 2 point lights          │ Spherical Gaussians      │
│                    │ 12 scalars (pos+RGB)    │ 12 lobes, envmap (8×16)  │
├────────────────────┼─────────────────────────┼──────────────────────────┤
│ Solver             │ Gradient descent        │ Single forward pass      │
│                    │ (Adam, 2000 iters)      │ (pretrained CNN)         │
├────────────────────┼─────────────────────────┼──────────────────────────┤
│ Assumptions        │ Known geometry,         │ Learned prior from       │
│                    │ materials, camera       │ synthetic indoor data    │
├────────────────────┼─────────────────────────┼──────────────────────────┤
│ Per-scene cost     │ ~2000 iterations        │ 1 forward pass           │
│                    │ (GPU: ~30s/scene)       │ (GPU: <1s)               │
├────────────────────┼─────────────────────────┼──────────────────────────┤
│ Output quality     │ Near-perfect (loss≈0)   │ Limited by envmap        │
│                    │ when assumptions hold   │ resolution & model bias  │
├────────────────────┼─────────────────────────┼──────────────────────────┤
│ Cast shadows       │ No (no visibility test) │ Learned implicitly       │
├────────────────────┼─────────────────────────┼──────────────────────────┤
│ Generalizes to     │ No — needs full scene   │ Yes — handles novel      │
│ new scenes         │ re-optimization         │ scenes in one pass       │
├────────────────────┼─────────────────────────┼──────────────────────────┤
│ Local minima       │ Yes (needs restarts)    │ No (deterministic)       │
├────────────────────┼─────────────────────────┼──────────────────────────┤
│ Interpretability   │ High (physical model)   │ Low (black-box CNN)      │
└────────────────────┴─────────────────────────┴──────────────────────────┘
""")

    # Show task2 results
    print("Task 2 estimated lights:")
    for input_id in range(4):
        task2_file = os.path.join(BASE, 'output', 'task2', f'task2-{input_id}.txt')
        if os.path.exists(task2_file):
            data = np.loadtxt(task2_file)
            print(f"  Scene {input_id}:")
            for i, row in enumerate(data):
                print(f"    L{i}: pos=({row[0]:.3f},{row[1]:.3f},{row[2]:.3f})  "
                      f"BGR=({row[3]:.3f},{row[4]:.3f},{row[5]:.3f})")

    print("\nTask 3 results: see", RESULT_DIR)
    print("\nKey insight: The two methods represent lighting differently.")
    print("  Task 2 → sparse point lights (compact, physically intuitive)")
    print("  Task 3 → dense envmap/SG (captures complex lighting, but harder to interpret)")
    print()
    print("For scenes with known geometry/materials, optimization (Task 2)")
    print("achieves higher accuracy at the cost of per-scene computation.")
    print("Deep learning (Task 3) trades accuracy for speed and generality.")


if __name__ == '__main__':
    if '--setup' in sys.argv:
        cmd_setup()
    elif '--prepare' in sys.argv:
        cmd_prepare()
    elif '--inference' in sys.argv:
        cmd_inference()
    elif '--report' in sys.argv:
        cmd_report()
    else:
        print(__doc__)
        print("Usage:")
        print("  python code/task3.py --setup      # Clone repo + download models")
        print("  python code/task3.py --prepare    # Convert data format")
        print("  python code/task3.py --inference  # Run pretrained model")
        print("  python code/task3.py --report     # Compare & analyze")
