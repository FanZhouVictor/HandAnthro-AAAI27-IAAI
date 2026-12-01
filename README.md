# HandAnthro

Code and supporting resources for **HandAnthro: Automated Hand Anthropometry from a Single Image**, accepted at IAAI-27 (Emerging Applications of AI track). Paper: [arXiv:2609.37855](https://arxiv.org/abs/2609.37855).

**Authors:** Fan Zhou, Shuairan Chen, Mengying Zhang, Yulin Wu, Sadegh Jafari, Sixing Yu, Rui Li, Ali Jannesari, and Guowen Song. Affiliations and author order follow the paper; see [CITATION.cff](CITATION.cff).

HandAnthro estimates 44 projected two-dimensional hand measurements, in millimetres, from one palm-up photograph of a hand on US Letter paper. It predicts 41 anatomical landmarks and derives 14 midpoints. The evaluated landmark model is **YOLOv11x-pose**. The other pretrained components are **SAM-HQ ViT-H** and **LaMa image inpainting**.

> **Run every command from the repository root**, the folder that contains this README, `main.py`, and `requirements.txt`. From any other folder the commands fail: `requirements.txt`, `main.py`, and `sample_input/` are not found, and the `../` paths used for the environment and outputs resolve to the wrong place.
>
> ```bash
> ls         # Windows: dir. The listing must include main.py and requirements.txt.
> ```

## Repository contents

Run all commands from the repository root (the directory containing `main.py` and `requirements.txt`):

```text
.
├── main.py                     # pipeline entry point
├── requirements.txt            # Python dependencies
├── setup_windows.bat           # Windows one-click setup and demo launcher
├── utils/                      # rectification, model downloads, helpers
├── schemas/                    # landmark and dimension definitions
├── sample_input/               # one runnable example
├── sample_output/              # reference outputs for the example
├── docs/                       # capture protocol
└── appendix.pdf                # supplementary appendix of the paper
```

The paper's supplementary appendix is included in the repository root as [`appendix.pdf`](appendix.pdf). The sample demonstrates execution; it has no released caliper ground truth and does not reproduce the study accuracy statistics.





## Installation

Use Python 3.10. Run the following commands from the repository root. Create the environment outside the repository to keep it out of source control.

On Windows, clone or extract this repository to a path containing only ASCII characters (an OpenCV file-I/O limitation); spaces are fine.

macOS or Linux with Python 3.10 installed:

```bash
# Run from the repository root (see the note at the top of this file).
python3.10 -m venv ../handanthro-env
source ../handanthro-env/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```


### Windows quick start

#### Option 1: run the setup script

Open the repository folder in File Explorer and double-click **`setup_windows.bat`**.

Nothing needs to be edited and no path needs to be typed. The script switches to its own folder before doing anything else, so it works wherever the repository was cloned or extracted and whatever extra parent folder a ZIP extractor created. It locates Anaconda, Miniconda, Miniforge, or a Python 3.10 installation, creates the `handanthro` environment, installs the pinned dependencies, verifies them, and then asks before running the sample. Answer `n` at that prompt to stop after installation.

From any prompt, including Anaconda Prompt, Command Prompt, PowerShell, and Windows Terminal, the same script takes an action argument:

| Command | Effect |
|---|---|
| `setup_windows.bat` | Install, verify, then ask before the sample run |
| `setup_windows.bat setup` | Install and verify only |
| `setup_windows.bat run` | Install, verify, and run the sample without asking |
| `setup_windows.bat check` | Report the folder, conda, and environment; install nothing |

Run `setup_windows.bat check` first to confirm the folder and the conda installation are found before committing to a multi-gigabyte download. Add `nopause` as a second argument to skip the closing keypress in scripted use.

#### Option 2: paste the commands yourself

Open the **Anaconda PowerShell Prompt**, or any PowerShell whose prompt already shows `(base)`, in the repository folder and paste the block below. It first checks that the current folder contains `main.py` and `requirements.txt` and stops with one message if it does not, so there is no placeholder path to replace and a wrong starting folder cannot send the later commands astray. Windows Terminal may ask you to confirm a multi-line paste.

```powershell
if (-not ((Test-Path 'main.py') -and (Test-Path 'requirements.txt'))) { Write-Host 'STOP: run this from the repository folder, the one containing main.py.' -ForegroundColor Red } else {
    conda create -n handanthro -c conda-forge --override-channels python=3.10 pip -y
    conda env config vars set PYTHONUTF8=1 -n handanthro
    conda activate handanthro
    python -m pip install --upgrade pip
    python -m pip install -r requirements.txt
    python test_installation.py
    python check_setup.py
    python main.py --input sample_input --output ..\handanthro_demo_outputs --device cpu
    python main.py --input sample_input --output ..\handanthro_demo_outputs --device cpu --no-pp
}
```

A prompt left waiting by `conda create` would consume the pasted lines that follow it. `-y` answers the confirmation prompt, and `-c conda-forge --override-channels` skips Anaconda's default channels, so the channel Terms-of-Service prompt of recent Anaconda and Miniconda installers never appears. The first `main.py` run downloads the model checkpoints. Results are written to `handanthro_demo_outputs\` next to the repository folder.

#### Windows troubleshooting

| Message | Cause and fix |
|---|---|
| `Set-Location : A positional parameter cannot be found that accepts argument 'C:\path\to\...'` | `cd /d` is Command Prompt syntax and PowerShell rejects it, and `C:\path\to\...` is a placeholder rather than a real path. Use `setup_windows.bat` or the PowerShell block above; neither needs a path. |
| `Could not open requirements file`, or `can't open file '...\main.py'` | The shell is not in the repository folder. A failed `cd` does not stop the rest of a pasted block, so every later command runs in the wrong folder. `setup_windows.bat` cannot fail this way because it sets its own folder. |
| `conda activate` reports that the shell is not configured | Run `conda init powershell` (or `conda init cmd.exe`), close the window, and open a new one. The Anaconda Prompt and Anaconda PowerShell Prompt are configured already. |
| `Cannot decode sample`, or an OpenCV read or write error | The extracted path holds characters outside the system code page. `python check_setup.py` reports this under `Install path`. Move the repository to a path of ASCII characters only; spaces are fine. |




On Windows, `setup_windows.bat` performs everything in this section and the sample run without any path editing; see [Windows quick start](#windows-quick-start). The equivalent manual commands follow.

Windows, or any system with Miniconda or Anaconda installed (on Windows, open the Anaconda Prompt). Run these from the repository root, like every other command in this file:

```text
conda create -n handanthro -c conda-forge --override-channels python=3.10 pip -y
conda env config vars set PYTHONUTF8=1 -n handanthro
conda activate handanthro
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Install every package with pip from `requirements.txt` as shown. Do not `conda install` torch, NumPy, or OpenCV into this environment: that replaces the pinned versions and can leave two `cv2` builds side by side. `PYTHONUTF8=1` makes Python read and write text files and console output as UTF-8 whenever the environment is active. Without it, Windows uses the legacy ANSI code page, which cannot encode the ✓ and ✗ symbols the scripts print when their output is redirected to a file.

Then check the environment:

```bash
python -m pip check
python test_installation.py
python check_setup.py
```

The environment checks inspect installed dependencies and setup. They do not by themselves establish that all three model downloads and end-to-end inference work. The documented runtime supports CPU and NVIDIA CUDA selection. The paper's Apple M3 timing refers to CPU execution. Installation and runtime checks on one machine do not certify other operating systems or GPUs.

On Apple Silicon, the official MediaPipe 0.10.21 universal2 wheel has an internal x86_64-only metadata tag. Consequently, `pip check` can report `mediapipe 0.10.21 is not supported on this platform` even though the installed native extensions contain both ARM64 and x86_64 code. No installed metadata was modified to suppress it. Other dependency errors still require investigation. MediaPipe also needs access to the macOS graphics service to initialize its Hands graph, even when the pipeline uses `--device cpu`; a sandbox that blocks this service can fail with `Could not create an NSOpenGLPixelFormat`.

## Model downloads and cache location

Model weights are **not included** in this repository. An internet connection is required for the first download. Subsequent runs reuse the local checkpoints.

| Component | Purpose | Checkpoint source |
|---|---|---|
| SAM-HQ ViT-H | Paper and hand segmentation during rectification | [`lkeab/hq-sam`](https://huggingface.co/lkeab/hq-sam), `sam_hq_vit_h.pth` |
| YOLOv11x-pose | Fine-tuned 41-landmark predictor | [`VictorFanZhou/HandAnthro`](https://huggingface.co/VictorFanZhou/HandAnthro), `best.pt` |
| LaMa | Complete the occluded paper-mask region | `lama-cleaner` upstream checkpoint, prefetched by the supplied downloader |

There is no YOLOv10 or LLaMA language model in the evaluated pipeline.

To keep downloads outside the repository on macOS or Linux:

```bash
export HANDANTHRO_MODEL_DIR="$HOME/.cache/handanthro/models"
export TORCH_HOME="$HOME/.cache/handanthro/torch"
python utils/model_download.py
```

On Windows PowerShell, set the same cache variables before running the downloader:

```powershell
$env:HANDANTHRO_MODEL_DIR = "$env:USERPROFILE\.cache\handanthro\models"
$env:TORCH_HOME = "$env:USERPROFILE\.cache\handanthro\torch"
python utils/model_download.py
```

`python utils/model_download.py` fetches all three components. `HANDANTHRO_MODEL_DIR` controls the SAM-HQ and YOLO checkpoint directory; `TORCH_HOME` controls the Torch cache used by LaMa (`hub/checkpoints/big-lama.pt`). Without these variables, SAM-HQ/YOLO use `models/` and LaMa uses the default Torch cache. The downloader also accepts `--models-dir`, `--torch-home`, and `--force`. The pipeline downloads missing components on first use. Allow several gigabytes of free disk space for checkpoints, dependencies, and download caches. Keep model caches and the Python environment out of source control; the default `models/` folder is git-ignored.

To use an existing trained checkpoint, pass `--model /path/to/best.pt`. The checkpoint must use the 41-point tensor index mapping `keypoints_name_id_dictionary` in `predict_hand_keypoints.py`. In `schemas/landmarks_41.json`, `model_index_order` records that index mapping, whereas `export_order` describes the JSON/Excel output order. `--models-dir /path/to/cache` overrides the SAM-HQ/YOLO cache directory for a pipeline run. `HANDANTHRO_YOLO_HF_REPO=<user>/<repo>` and `HANDANTHRO_YOLO_HF_REVISION=<revision>` change the YOLO download source; using different weights is not a reproduction of the supplied model. The default downloader pins the Hugging Face source revisions and verifies LaMa against its upstream MD5 checksum, including a cached LaMa file. SAM-HQ/YOLO cache hits are checked for nonempty files.

## Run the sample

After installation, run these commands from the repository root. The explicit output path keeps new outputs outside the repository and leaves the reference outputs in `sample_output/` untouched:

```bash
# A3: geometry-constrained refinement enabled
python main.py --input sample_input/ --output ../handanthro_demo_outputs/ --device cpu

# A2: the current code disables all landmark corrections
python main.py --input sample_input/ --output ../handanthro_demo_outputs/ --device cpu --no-pp
```

Use `--device auto` to select CUDA when available, or `--device cuda` to require it. Inspect the batch summary as well as the output files for completion.

For your own photographs, replace `sample_input/` with a folder containing JPEG or PNG files. Files are read from that folder directly, without recursive traversal, and must have distinct names before the file extension. Place one hand flat on US Letter paper (8.5 × 11 inches), palm up and fingers spread. Keep all four paper corners in frame and the wrist crease inside the paper boundary. Other paper sizes are not interchangeable with the fixed metric conversion. See the [capture protocol](docs/capture_protocol.md).

Outputs for each completed image are stored under `<output>/with_post_processing/<image_stem>/` for A3, or `<output>/without_post_processing/<image_stem>/` for A2:

| Output | Contents |
|---|---|
| `results.xlsx` | 44 dimension values and endpoint labels; see `schemas/dimensions_44.json` for D1–D44 order |
| `visualization.jpg` | Final landmark and dimension overlay |
| `predicted_keypoints.json` | Final 41 landmark coordinates in the canonical 720 × 932 pixel frame: uncorrected for current A2, refined for A3 |
| `pt.jpg`, `rmbg.jpg` | Rectified and background-whitened images |
| `intermediates/` | Intermediate masks and diagnostic visualizations, including `yolo_raw_keypoints_before_pp.jpg` |

`predicted_keypoints.json` is beside `results.xlsx`, not inside `intermediates/`. For A3 it is not a raw YOLO-prediction export. Batch logs are written in the mode-specific output directory. Timing from a sample run is not the paper's cohort-level runtime.

Reference outputs for the included sample, produced with the two commands above on CPU, are in [`sample_output/`](sample_output/). Small numerical differences between machines are possible.

## Pipeline

| Stage | Module | Operation |
|---|---|---|
| Orientation | `utils/auto_rotate.py` | Rotate by 0/90/180/270 degrees |
| Perspective rectification (PR) | `utils/perspective/pipeline.py` | Adaptive MediaPipe prompts, SAM-HQ masks, LaMa paper-mask completion, quadrilateral detection, and homography |
| Background whitening (BW) | `remove_hand_background.py` | Reuse the undilated PR hand mask, warp it with the same homography, and set background pixels to white |
| Landmark prediction | `predict_hand_keypoints.py` | Fine-tuned YOLOv11x-pose prediction |
| Post-processing (PP; A3) | `predict_hand_keypoints.py` | Geometry and contour corrections |
| Measurement and export | `predict_hand_keypoints.py` | Fixed dimension endpoints, metric conversion, spreadsheet and image exports |

The CLI provides the final A3 configuration and its A2 counterpart. The A0/A1 training configurations, other trained ablation models, baseline implementations, training drivers, and private-data evaluation drivers are not included.

## Study evidence and data access

The controlled evaluation comprised 720 captures from 45 participants, with 704 complete outputs. The researcher-assisted field pilot comprised 268 retained images, with 260 complete outputs. Aggregated results are reported in the paper and its [appendix](appendix.pdf).

Participant-level study images, measurements, caliper readings, landmark annotations, and split manifests are not released. The included example is a photograph of an author's own hand with the fingerprints obscured by mosaic. It is not from any study participant and is separate from the private study data; see [ETHICS_AND_PRIVACY.md](ETHICS_AND_PRIVACY.md). No public Zenodo image dataset or DOI is asserted here.

## License and citation

The code in this repository is released under the [PolyForm Noncommercial License 1.0.0](LICENSE): it may be used, modified, and shared for non-commercial purposes only. The trained HandAnthro landmark weights are released under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Third-party components have their own terms; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and the upstream distributions.

The paper has been accepted at IAAI-27; the proceedings version is not yet published. Until it is, please cite the arXiv version (also recorded in [CITATION.cff](CITATION.cff)):

```bibtex
@article{zhou2026handanthro,
  title   = {HandAnthro: Automated Hand Anthropometry from a Single Image},
  author  = {Zhou, Fan and Chen, Shuairan and Zhang, Mengying and Wu, Yulin and Jafari, Sadegh and Yu, Sixing and Li, Rui and Jannesari, Ali and Song, Guowen},
  journal = {arXiv preprint arXiv:2609.37855},
  year    = {2026},
  note    = {Accepted at IAAI-27}
}
```
