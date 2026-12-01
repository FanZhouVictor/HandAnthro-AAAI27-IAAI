"""Download the three HandAnthro checkpoints without bundling model weights.

SAM-HQ and the trained YOLO11 pose checkpoint use Hugging Face. LaMa uses
lama-cleaner 1.2.5's upstream URL and PyTorch Hub cache (configurable with
TORCH_HOME). LaMa is an image inpainting model, not the LLaMA language model.

Run ``python utils/model_download.py --help`` for the standalone downloader.
"""

import argparse
import hashlib
import os
import sys
import tempfile
from pathlib import Path
from typing import Dict, Tuple
from urllib.parse import urlparse

SAM_HF_REPO = "lkeab/hq-sam"
SAM_FILENAME = "sam_hq_vit_h.pth"
SAM_HF_REVISION = os.environ.get(
    "HANDANTHRO_SAM_HF_REVISION", "09b02a333b37772133eff3997bdba997867374b7"
)

# The paper uses the trained YOLO11 pose checkpoint, not a generic detector.
_DEFAULT_YOLO_REPO = "VictorFanZhou/HandAnthro"
YOLO_HF_REPO = os.environ.get("HANDANTHRO_YOLO_HF_REPO", _DEFAULT_YOLO_REPO)
YOLO_FILENAME = "best.pt"
YOLO_HF_REVISION = os.environ.get(
    "HANDANTHRO_YOLO_HF_REVISION",
    "da1c1fbd6bfa8038a6c32276fbbdcf507c86cd3c" if YOLO_HF_REPO == _DEFAULT_YOLO_REPO else None,
)


def get_models_dir() -> Path:
    """SAM-HQ/YOLO cache; set HANDANTHRO_MODEL_DIR to keep weights elsewhere."""
    directory = os.environ.get("HANDANTHRO_MODEL_DIR")
    models_dir = (Path(directory).expanduser() if directory else
                  Path(__file__).resolve().parent.parent / "models")
    models_dir.mkdir(parents=True, exist_ok=True)
    return models_dir.resolve()


def _has_file(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def check_models_exist() -> Tuple[bool, bool]:
    """Return SAM-HQ/YOLO file presence only; this does not test model loading."""
    models_dir = get_models_dir()
    return _has_file(models_dir / SAM_FILENAME), _has_file(models_dir / YOLO_FILENAME)


def get_lama_model_path() -> Path:
    """Resolve the exact cache/local path consumed by pinned lama-cleaner."""
    from lama_cleaner.model.lama import LAMA_MODEL_URL
    from torch.hub import get_dir

    if Path(LAMA_MODEL_URL).is_file():
        return Path(LAMA_MODEL_URL).expanduser().resolve()
    return Path(get_dir()) / "checkpoints" / Path(urlparse(LAMA_MODEL_URL).path).name


def _md5(path: Path) -> str:
    # This is the upstream LaMa integrity checksum, not an authentication primitive.
    digest = hashlib.md5()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def download_single_model(repo_id: str, filename: str, desc: str,
                          max_retries: int = 3, force: bool = False,
                          revision: str = None) -> str:
    """Download a Hugging Face checkpoint, raising on failed/empty downloads."""
    from huggingface_hub import hf_hub_download

    if max_retries < 1:
        raise ValueError("max_retries must be at least 1")
    models_dir = get_models_dir()
    for attempt in range(1, max_retries + 1):
        try:
            print(f"Downloading {desc} (attempt {attempt}/{max_retries})...", flush=True)
            local_path = hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                revision=revision,
                cache_dir=str(models_dir / '.hf_cache'),
                local_dir=str(models_dir),
                local_dir_use_symlinks=False,
                force_download=force,
            )
            if not _has_file(Path(local_path)):
                raise RuntimeError(f"Downloaded checkpoint is missing or empty: {local_path}")
            print(f"✓ {desc}: {local_path}", flush=True)
            return str(local_path)
        except Exception as exc:
            if attempt == max_retries:
                raise RuntimeError(f"Failed to download {desc}: {exc}") from exc
            print(f"⚠ Download failed: {exc}. Retrying...", flush=True)


def download_lama_model(force: bool = False) -> str:
    """Download LaMa atomically and verify its upstream MD5, including cache hits."""
    from lama_cleaner.model.lama import LAMA_MODEL_URL, LAMA_MODEL_MD5
    from torch.hub import download_url_to_file

    path = get_lama_model_path()
    if _has_file(path) and not force:
        if LAMA_MODEL_MD5 and _md5(path) != LAMA_MODEL_MD5:
            raise RuntimeError(f"LaMa checksum mismatch at {path}; retry with --force.")
        print(f"✓ LaMa found locally (checksum verified): {path}", flush=True)
        return str(path)
    if Path(LAMA_MODEL_URL).is_file():
        raise ValueError("--force cannot re-download a local LAMA_MODEL_URL; use an upstream URL.")
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=path.name + '.', suffix='.download', dir=path.parent)
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        print(f"Downloading LaMa from {LAMA_MODEL_URL} to {path}...", flush=True)
        download_url_to_file(LAMA_MODEL_URL, str(temporary), progress=True)
        if not _has_file(temporary):
            raise RuntimeError("LaMa download is empty.")
        if LAMA_MODEL_MD5 and _md5(temporary) != LAMA_MODEL_MD5:
            raise RuntimeError("LaMa download checksum does not match lama-cleaner's upstream checkpoint.")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"✓ LaMa downloaded and checksum verified: {path}", flush=True)
    return str(path)


def download_models(force: bool = False, include_yolo: bool = True) -> Dict[str, str]:
    """Download SAM-HQ, trained YOLO11 pose and LaMa; reuse cached files.

    Set include_yolo=False when a custom pose checkpoint was supplied to main.py.
    Successful download does not by itself establish successful model inference.
    """
    models_dir = get_models_dir()
    print(f"SAM-HQ/YOLO cache: {models_dir}", flush=True)
    print("LaMa uses the PyTorch Hub cache; set TORCH_HOME to relocate it.", flush=True)
    model_paths = {}
    sources = [('sam', SAM_HF_REPO, SAM_FILENAME, 'SAM-HQ ViT-H', SAM_HF_REVISION)]
    if include_yolo:
        sources.append(('yolo', YOLO_HF_REPO, YOLO_FILENAME, 'trained YOLO11 pose', YOLO_HF_REVISION))
    for name, repo, filename, description, revision in sources:
        path = models_dir / filename
        if _has_file(path) and not force:
            print(f"✓ {description} found locally: {path}", flush=True)
            model_paths[name] = str(path)
        else:
            model_paths[name] = download_single_model(repo, filename, description,
                                                     force=force, revision=revision)
    model_paths['lama'] = download_lama_model(force=force)
    return model_paths


def get_model_paths() -> Dict[str, str]:
    """Return paths to all three nonempty checkpoints, without downloading."""
    models_dir = get_models_dir()
    paths = {'sam': models_dir / SAM_FILENAME, 'yolo': models_dir / YOLO_FILENAME,
             'lama': get_lama_model_path()}
    missing = [name for name, path in paths.items() if not _has_file(path)]
    if missing:
        raise FileNotFoundError(f"Missing models: {', '.join(missing)}. Run python utils/model_download.py.")
    return {name: str(path) for name, path in paths.items()}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--force', action='store_true', help='Re-download checkpoints even if cached')
    parser.add_argument('--models-dir', help='SAM-HQ/YOLO cache directory (HANDANTHRO_MODEL_DIR)')
    parser.add_argument('--torch-home', help='PyTorch cache directory for LaMa (TORCH_HOME)')
    args = parser.parse_args()
    if args.models_dir:
        os.environ['HANDANTHRO_MODEL_DIR'] = str(Path(args.models_dir).expanduser().resolve())
    if args.torch_home:
        os.environ['TORCH_HOME'] = str(Path(args.torch_home).expanduser().resolve())
    try:
        paths = download_models(force=args.force)
        print("\nDownloaded/cached checkpoint paths:")
        for name, path in paths.items():
            print(f"  {name}: {path}")
        print("To verify inference, run main.py on a sample image.")
        return 0
    except Exception as exc:
        print(f"✗ Model download failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
