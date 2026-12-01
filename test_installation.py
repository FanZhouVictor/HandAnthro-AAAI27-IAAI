"""Check dependency imports and the exact APIs used by HandAnthro.

This script does not download checkpoints or claim to validate model inference.
Run main.py on a sample image after this check passes.
"""

import importlib
import sys


# Import concrete submodules as well as package roots: importing lama_cleaner
# alone does not exercise its schema/ML dependency compatibility.
DEPENDENCIES = [
    ('PyTorch', 'torch'),
    ('torchvision', 'torchvision'),
    ('ultralytics', 'ultralytics'),
    ('OpenCV', 'cv2'),
    ('MediaPipe', 'mediapipe'),
    ('SAM-HQ', 'segment_anything_hq'),
    ('LaMa implementation', 'lama_cleaner.model.lama'),
    ('LaMa configuration', 'lama_cleaner.schema'),
    ('NumPy', 'numpy'),
    ('Pillow', 'PIL'),
    ('SciPy', 'scipy'),
    ('scikit-image', 'skimage'),
    ('pandas', 'pandas'),
    ('openpyxl', 'openpyxl'),
    ('Hugging Face Hub', 'huggingface_hub'),
    ('transformers', 'transformers'),
    ('tqdm', 'tqdm'),
]


def test_package(package_name, import_name=None):
    """Import the requested module and report import/ABI/runtime failures."""
    try:
        module = importlib.import_module(import_name or package_name)
        version = getattr(module, '__version__', 'import OK')
        print(f"✓ {package_name:30} {version}")
        return True
    except Exception as exc:
        print(f"✗ {package_name:30} {type(exc).__name__}: {exc}")
        return False


def check_runtime_apis():
    """Exercise compiled operators and import the actual pipeline, without weights."""
    checks = [
        ('PyTorch/torchvision CPU operator', _check_torchvision),
        ('MediaPipe Hands API', _check_mediapipe),
        ('Pipeline module imports', _check_pipeline_imports),
        ('LaMa configuration construction', _check_lama_config),
    ]
    all_ok = True
    for label, check in checks:
        try:
            check()
            print(f"✓ {label}")
        except Exception as exc:
            print(f"✗ {label}: {type(exc).__name__}: {exc}")
            all_ok = False
    return all_ok


def _check_torchvision():
    import torch
    from torchvision.ops import nms

    kept = nms(torch.tensor([[0., 0., 2., 2.], [0., 0., 2., 2.]]),
               torch.tensor([0.9, 0.8]), 0.5)
    if kept.tolist() != [0]:
        raise RuntimeError('Unexpected torchvision NMS result')


def _check_mediapipe():
    import mediapipe as mp

    if not callable(mp.solutions.hands.Hands):
        raise RuntimeError('The MediaPipe Hands API required by this release is unavailable')


def _check_pipeline_imports():
    for module in ('utils.model_utils', 'utils.auto_rotate', 'hand_perspective_transformation',
                   'remove_hand_background', 'predict_hand_keypoints', 'main'):
        importlib.import_module(module)


def _check_lama_config():
    from lama_cleaner.schema import Config
    from utils.config import ProcessingConfig

    Config(ldm_steps=ProcessingConfig.LAMA_LDM_STEPS,
           hd_strategy=ProcessingConfig.LAMA_HD_STRATEGY,
           hd_strategy_crop_margin=ProcessingConfig.LAMA_HD_STRATEGY_CROP_MARGIN,
           hd_strategy_crop_trigger_size=ProcessingConfig.LAMA_HD_STRATEGY_CROP_TRIGGER_SIZE,
           hd_strategy_resize_limit=ProcessingConfig.LAMA_HD_STRATEGY_RESIZE_LIMIT)


def main():
    print('INSTALLATION AND API VERIFICATION')
    print(f'Python: {sys.version}')
    all_ok = True
    for package, module in DEPENDENCIES:
        all_ok = test_package(package, module) and all_ok
    all_ok = check_runtime_apis() and all_ok
    if all_ok:
        print('\n✓ Dependency imports and API checks passed.')
        print('Checkpoints and end-to-end inference are not tested by this script.')
        print('Next: python main.py --input sample_input/ --device cpu')
        return 0
    print('\n✗ Installation/API checks failed. Fix the errors above before running the pipeline.')
    print('Install the documented environment with: python -m pip install -r requirements.txt')
    return 1


if __name__ == '__main__':
    sys.exit(main())
