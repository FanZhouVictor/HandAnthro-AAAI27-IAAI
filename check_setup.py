"""Preflight dependencies, pipeline imports, sample images, and output access.

Default checks inspect local checkpoint presence only. Use --download-models
to actually fetch all three checkpoint files. A reachable website homepage is
not evidence that any particular checkpoint is available or usable.
"""

import argparse
import os
import sys
import tempfile
from pathlib import Path

from test_installation import DEPENDENCIES, check_runtime_apis, test_package


def check_python_version():
    version = sys.version_info
    print(f'Python {version.major}.{version.minor}.{version.micro}')
    if version.major == 3 and 10 <= version.minor <= 11:
        return True
    print('Use Python 3.10 (the validated environment); dependency pins require Python >=3.10.')
    return False


def check_dependencies():
    all_ok = True
    for package, module in DEPENDENCIES:
        all_ok = test_package(package, module) and all_ok
    return check_runtime_apis() and all_ok


def check_install_path():
    """Reject extraction paths that OpenCV's file I/O cannot represent.

    OpenCV opens image files through the narrow system code page, so a path
    holding characters outside it fails later with an unhelpful decode error
    rather than a path error.
    """
    code_dir = Path(__file__).resolve().parent
    path_text = str(code_dir)
    print(f'Package path: {path_text}')
    non_ascii = sorted({char for char in path_text if ord(char) > 127})
    if not non_ascii:
        return True
    encoding = 'mbcs' if os.name == 'nt' else (sys.getfilesystemencoding() or 'utf-8')
    try:
        path_text.encode(encoding, errors='strict')
    except (UnicodeEncodeError, LookupError):
        print(f'The {encoding} code page cannot represent: {"".join(non_ascii)}')
        print('Move the extracted package to a path of ASCII characters only; '
              'spaces are fine.')
        return False
    print(f'Non-ASCII characters {"".join(non_ascii)} encode under {encoding}, '
          'but an ASCII-only path is the tested configuration.')
    return True


def check_standalone_code():
    code_dir = Path(__file__).resolve().parent
    required = ('main.py', 'hand_perspective_transformation.py', 'remove_hand_background.py',
                'predict_hand_keypoints.py', 'utils/__init__.py', 'utils/model_download.py')
    missing = [name for name in required if not (code_dir / name).is_file()]
    if missing:
        print(f'Missing code files: {", ".join(missing)}')
        return False
    return True


def check_sample_images():
    sample_dir = Path(__file__).resolve().parent / 'sample_input'
    if not sample_dir.is_dir():
        print('sample_input/ is missing.')
        return False
    images = sorted(path for path in sample_dir.iterdir()
                    if path.is_file() and path.suffix.lower() in {'.jpg', '.jpeg', '.png'})
    if not images:
        print('No sample images found.')
        return False
    # Verify the files decode, rather than trusting image filename extensions.
    import cv2
    for path in images:
        if cv2.imread(str(path)) is None:
            print(f'Cannot decode sample: {path.name}')
            return False
    print(f'{len(images)} sample images decode successfully.')
    return True


def check_model_download(download=False):
    from utils.model_download import (SAM_FILENAME, YOLO_FILENAME, download_models,
                                      get_models_dir, get_lama_model_path)
    if download:
        paths = download_models()
        for name, path in paths.items():
            print(f'{name}: {path}')
        print('All three checkpoint files are available; model inference is still untested here.')
        return True
    directory = get_models_dir()
    paths = {'SAM-HQ': directory / SAM_FILENAME, 'YOLO11 pose': directory / YOLO_FILENAME,
             'LaMa': get_lama_model_path()}
    for name, path in paths.items():
        present = path.is_file() and path.stat().st_size > 0
        print(f'{name}: {"present" if present else "missing"} ({path})')
    print('Model download and loading NOT verified. Use --download-models, then run main.py.')
    return None


def check_output_directory(output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryFile(dir=output_dir) as probe:
        probe.write(b'HandAnthro output write check')
        probe.flush()
    print(f'Writable output: {output_dir}')
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download-models', action='store_true',
                        help='Actually download all three checkpoints; several GB of disk/network use')
    parser.add_argument('--models-dir', help='SAM-HQ/YOLO cache (HANDANTHRO_MODEL_DIR)')
    parser.add_argument('--torch-home', help='LaMa PyTorch cache (TORCH_HOME)')
    parser.add_argument('--output', default=str(Path(__file__).resolve().parent / 'sample_output'),
                        help='Output directory to check for write access')
    args = parser.parse_args()
    if args.models_dir:
        os.environ['HANDANTHRO_MODEL_DIR'] = str(Path(args.models_dir).expanduser().resolve())
    if args.torch_home:
        os.environ['TORCH_HOME'] = str(Path(args.torch_home).expanduser().resolve())
    checks = [
        ('Python version', check_python_version),
        ('Install path', check_install_path),
        ('Dependency/API compatibility', check_dependencies),
        ('Standalone code', check_standalone_code),
        ('Sample images', check_sample_images),
        ('Model downloads' if args.download_models else 'Model cache inventory',
         lambda: check_model_download(args.download_models)),
        ('Output directory', lambda: check_output_directory(Path(args.output).expanduser())),
    ]
    results = []
    for name, check in checks:
        print(f'\n{name}:')
        try:
            passed = check()
        except Exception as exc:
            print(f'{type(exc).__name__}: {exc}')
            passed = False
        results.append((name, passed))
    print('\nSETUP SUMMARY')
    for name, passed in results:
        print(f'{"PASS" if passed else "NOT VERIFIED" if passed is None else "FAIL"}: {name}')
    if any(passed is False for _, passed in results):
        print('\nFix the failed checks above before running main.py.')
        return 1
    print('\nLocal preflight passed. End-to-end model inference is not tested by this script.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
