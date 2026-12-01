<h1 align="center">HandAnthro: Automated Hand Anthropometry from a Single Image</h1>

<p align="center">
  Fan Zhou<sup>1</sup> · Shuairan Chen<sup>1</sup> · Mengying Zhang<sup>1</sup> · Yulin Wu<sup>1</sup> · Sadegh Jafari<sup>1</sup><br>
  Sixing Yu<sup>2</sup> · Rui Li<sup>1</sup> · Ali Jannesari<sup>1</sup> · Guowen Song<sup>1</sup><br>
  <sup>1</sup>Iowa State University &nbsp;&nbsp; <sup>2</sup>Microsoft
</p>

<p align="center">
  <b>AAAI 2027 Innovative Applications of AI Submission</b><br>
  <a href="https://aaai.org/conference/aaai/aaai-27/iaai-27-call/">Thirty-Ninth Annual Conference on Innovative Applications of Artificial Intelligence (IAAI-27)</a><br>
  Emerging Applications of AI track · <b>Oral presentation</b>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2609.37855"><img alt="Paper on arXiv" src="https://img.shields.io/badge/arXiv-2609.37855-b31b1b?logo=arxiv&logoColor=white"></a>
  <a href="https://aaai.org/conference/aaai/aaai-27/iaai-27-call/"><img alt="AAAI 2027, IAAI-27 oral" src="https://img.shields.io/badge/AAAI%202027-IAAI--27%20Oral-1f6feb"></a>
  <a href="https://huggingface.co/VictorFanZhou/HandAnthro"><img alt="Model on Hugging Face" src="https://img.shields.io/badge/Hugging%20Face-Model-ffcc4d?logo=huggingface&logoColor=black"></a>
  <a href="LICENSE"><img alt="License: non-commercial" src="https://img.shields.io/badge/License-Non--commercial-lightgrey"></a>
  <img alt="Python 3.10" src="https://img.shields.io/badge/Python-3.10-3776ab?logo=python&logoColor=white">
</p>

<p align="center">
  <a href="#results">Results</a> ·
  <a href="#example">Example</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#license-and-citation">Citation</a>
</p>

<p align="center">
  <img src="docs/assets/workflow.jpg" width="820" alt="HandAnthro workflow: a phone photo of a hand on paper is rectified, background-whitened, landmarked, refined, and returned as 44 measurements">
</p>

<p align="center"><em>From one smartphone photo to 44 hand measurements: (a) capture in the mobile app, (b) perspective rectification, (c) background whitening, (d) landmark prediction, (e) geometry-constrained refinement, (f) the 44 dimensions shown to the user.</em></p>

HandAnthro estimates 44 projected two-dimensional hand measurements, in millimetres, from one palm-up photograph of a hand on US Letter paper. It predicts 41 anatomical landmarks and derives 14 midpoints. The evaluated landmark model is **YOLOv11x-pose**. The other pretrained components are **SAM-HQ ViT-H** and **LaMa image inpainting**.

## Highlights

- **One photo in, 44 measurements out.** A smartphone and a sheet of US Letter paper are all the capture equipment needed, and landmarks are placed automatically.
- **3.80 mm mean absolute error against calipers**, averaged over 44 dimensions on 704 captures from 45 held-out participants.
- **97.8% of controlled captures completed** (704 of 720) across two smartphones, two backgrounds, and two camera angles, and 97.0% (260 of 268) in a researcher-assisted firefighter field pilot.
- **About 4 seconds per image on a GPU** and 26 seconds on an Apple M3 processor, against an operator-estimated 15 minutes per hand with calipers.

## Results

All numbers are from the paper and its [appendix](appendix.pdf).

### Accuracy against calipers

The controlled evaluation used 45 held-out participants with 16 captures each; 704 of the 720 captures produced complete outputs. The reference is the mean of two trained operators' caliper measurements.

| Hand region | Dimensions | MAE (mm) |
|---|---:|---:|
| **All** | 44 | **3.80** |
| Non-thumb fingers | 28 | 2.48 |
| Thumb | 5 | 6.04 |
| Palm and wrist | 11 | 6.17 |

<p align="center">
  <img src="docs/assets/error_map.jpg" width="760" alt="Left: box plot of per-dimension MAE with mean 3.80 mm. Right: a hand with each measured line coloured by its error">
</p>

<p align="center"><em>Per-dimension error on the 704 complete captures. Left: distribution over the 44 dimensions (median 3.45 mm, mean 3.80 mm). Right: each measured line coloured by its error.</em></p>

### Across capture conditions

<p align="center">
  <img src="docs/assets/capture_conditions.png" width="420" alt="Bar charts: MAE of 3.83 mm on Android, 3.78 mm on iPhone, 3.80 mm on both backgrounds, 4.18 mm top-down and 3.44 mm oblique; within-person changes of 0.46, 0.88 and 2.36 mm">
</p>

Accuracy is nearly the same on the two smartphones (3.83 and 3.78 mm) and on the two backgrounds (3.80 mm each). Camera angle matters most: 4.18 mm top-down against 3.44 mm oblique.

### What each stage adds

The pipeline was built up in four steps. A0 predicts landmarks on the original photo, A1 adds perspective rectification, A2 adds background whitening, and A3 adds geometry-constrained refinement.

<table align="center">
  <tr>
    <td align="center"><img src="docs/assets/ablation_a0.jpg" width="190" alt="A0: landmarks predicted on the original photo, with several lines far off the hand"><br><sub>A0: original photo</sub></td>
    <td align="center"><img src="docs/assets/ablation_a1.jpg" width="190" alt="A1: landmarks after perspective rectification"><br><sub>A1: + perspective rectification</sub></td>
    <td align="center"><img src="docs/assets/ablation_a2.jpg" width="190" alt="A2: landmarks after background whitening"><br><sub>A2: + background whitening</sub></td>
    <td align="center"><img src="docs/assets/ablation_a3.jpg" width="190" alt="A3: landmarks after geometry-constrained refinement"><br><sub>A3: + refinement</sub></td>
  </tr>
</table>

<p align="center"><em>Representative outputs across the four progressive configurations.</em></p>

Refinement (A2 to A3) lowers the mean landmark error on 45 annotated images from 11.18 px to 7.83 px, a 29.9% improvement. The dimension MAE stays about the same: 3.707 mm without refinement and 3.804 mm with it.

### Comparison with baselines

To test a stage, it was swapped for a baseline while the rest of the pipeline stayed the same.

#### Perspective rectification vs. CH-PR

**Baseline.** CH-PR (Canny–Hough perspective rectification) is a learning-free method. It detects edges with the Canny detector, extracts line segments with the probabilistic Hough transform, fits the four sides of the paper, and warps the image from their corner intersections. It replaces HandAnthro's whole rectification stage.

<table align="center">
  <tr>
    <td align="center"><img src="docs/assets/pr_handanthro.jpg" height="270" alt="HandAnthro: the detected quadrilateral follows the paper sheet"><br><sub>HandAnthro</sub></td>
    <td align="center"><img src="docs/assets/pr_chpr.jpg" height="270" alt="CH-PR: the detected quadrilateral misses the paper sheet"><br><sub>CH-PR baseline</sub></td>
    <td align="center"><img src="docs/assets/pr_mae.jpg" height="270" alt="Bar chart: MAE of 3.66 mm for HandAnthro and 10.68 mm for CH-PR on 406 matched captures"><br><sub>Error on the captures both completed</sub></td>
  </tr>
</table>

| | HandAnthro | CH-PR |
|---|---:|---:|
| Captures completed (of 720) | **704** | 412 |
| MAE on the 406 captures both completed | **3.66 mm** | 10.68 mm |

#### Background whitening vs. three background-removal tools

**Baselines.** REMBG, BackgroundRemover, and CarveKit are off-the-shelf background-removal tools. Each replaced HandAnthro's background-whitening stage on the same 704 rectified images, with rectification, landmark prediction, and refinement unchanged. HandAnthro instead reuses the hand mask already produced during rectification.

<p align="center">
  <img src="docs/assets/bw_comparison.jpg" width="820" alt="Two input photos and the background-whitened results from HandAnthro, REMBG, BackgroundRemover and CarveKit">
</p>

<p align="center"><em>Representative images. The three baselines often keep shadows between the fingers, which blurs the hand boundary; HandAnthro gives a clean separation.</em></p>

| Method | MAE (mm) | Time per image (ms) |
|---|---:|---:|
| **HandAnthro** | **3.80** | **17** |
| REMBG | 4.26 | 93 |
| BackgroundRemover | 4.26 | 188 |
| CarveKit | 4.71 | 379 |

<p align="center">
  <img src="docs/assets/bw_runtime.png" width="440" alt="Scatter plot of background-stage runtime against dimension MAE: HandAnthro at 17 ms and 3.80 mm, the three baselines slower and less accurate">
</p>

<p align="center"><em>Runtime of the background stage against dimension error on the 704 complete captures (NVIDIA RTX 4000 Ada GPU; the time axis is logarithmic).</em></p>

The speed comes from reusing the mask. Run from scratch on each rectified image, HandAnthro's segmentation took 1213 ms, against 93 ms for REMBG.

### Field pilot

In a researcher-assisted mobile-app pilot with firefighters, HandAnthro returned all 44 dimensions for 260 of 268 retained images (97.0%). Sex-specific group means differed from an independent national firefighter reference by 2.40 mm on average across 28 comparisons. This checks population-level plausibility, not individual accuracy.

## Example

The repository includes one runnable example, a photograph of an author's own hand, with its reference outputs in [`sample_output/`](sample_output/).

<table align="center">
  <tr>
    <td align="center"><img src="docs/assets/sample_input_preview.jpg" width="190" alt="Input photo of a hand on paper"><br><sub>Input photo</sub></td>
    <td align="center"><img src="sample_output/with_post_processing/sampleinput1/pt.jpg" width="190" alt="Perspective-rectified image"><br><sub>Rectified</sub></td>
    <td align="center"><img src="sample_output/with_post_processing/sampleinput1/rmbg.jpg" width="190" alt="Background-whitened image"><br><sub>Background whitened</sub></td>
    <td align="center"><img src="sample_output/with_post_processing/sampleinput1/visualization.jpg" width="190" alt="41 landmarks and 44 dimensions drawn on the hand"><br><sub>41 landmarks, 44 dimensions</sub></td>
  </tr>
</table>

Measurements are written to `results.xlsx`. Four of the 44 rows for this example:

| Dimension | Endpoints | Value (mm) |
|---|---|---:|
| Thumb length | `T1_to_T6` | 71.6 |
| Index finger first-knuckle width | `I2_to_I3` | 16.3 |
| Hand width | `P1_to_P2` | 95.6 |
| Wrist width | `W1_to_W2` | 70.5 |

## How it works

<p align="center">
  <img src="docs/assets/rectification.jpg" width="820" alt="Rectification steps: input image, paper mask, hand mask, dilated mask, inpainted paper, detected quadrilateral, rectified image">
</p>

<p align="center"><em>Occlusion-aware perspective rectification. The wrist hides part of the paper edge, so the paper mask is completed by inpainting before the four corners are detected.</em></p>

<p align="center">
  <img src="docs/assets/refinement.jpg" width="520" alt="Diagram: predicted finger landmarks are rotated and scaled about the finger root so that the tip lies on the contour">
</p>

<p align="center"><em>Geometry-constrained refinement. Each finger's predicted landmarks are rotated and scaled about the finger root so that the tip lies on the hand contour.</em></p>

The stage-by-stage modules are listed under [Pipeline](#pipeline).

## Quick start

```bash
git clone https://github.com/FanZhouVictor/HandAnthro-AAAI27-IAAI.git
cd HandAnthro-AAAI27-IAAI
python3.10 -m venv ../handanthro-env && source ../handanthro-env/bin/activate
python -m pip install -r requirements.txt
python main.py --input sample_input/ --output ../handanthro_demo_outputs/ --device cpu
```

The first run downloads the model checkpoints (several gigabytes). On Windows, double-click `setup_windows.bat` instead. Full installation notes, model sources, and troubleshooting follow.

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

The paper has been accepted at IAAI-27 as an oral presentation; the proceedings version is not yet published. Until it is, please cite the arXiv version (also recorded in [CITATION.cff](CITATION.cff)):

```bibtex
@article{zhou2026handanthro,
  title   = {HandAnthro: Automated Hand Anthropometry from a Single Image},
  author  = {Zhou, Fan and Chen, Shuairan and Zhang, Mengying and Wu, Yulin and Jafari, Sadegh and Yu, Sixing and Li, Rui and Jannesari, Ali and Song, Guowen},
  journal = {arXiv preprint arXiv:2609.37855},
  year    = {2026},
  note    = {Accepted at IAAI-27}
}
```
