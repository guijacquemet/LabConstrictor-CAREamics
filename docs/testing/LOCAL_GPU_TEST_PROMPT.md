# Prompt: test LabConstrictor-CAREamics on a computer with a GPU

Paste everything below the line into Claude Code on the computer to test (Windows or Linux with an NVIDIA GPU, or a Mac
with Apple Silicon). It installs the released app, checks that training uses the GPU, runs both notebooks and the Fiji /
napari tools on the lab's full example datasets, and writes a report. It changes nothing in the repository without asking.

---

You are testing the released LabConstrictor app **LabConstrictor-CAREamics** on this computer, which has a GPU. The app
ports the ZeroCostDL4Mic Noise2Void 2D and CARE 2D notebooks to CAREamics (PyTorch). Repository:
https://github.com/guijacquemet/LabConstrictor-CAREamics (read `AGENTS.md`, `README.md` and `docs/screenshots/README.md`
first). Latest release: https://github.com/guijacquemet/LabConstrictor-CAREamics/releases/latest

Rules: do not edit the repository or push anything; do not install anything system-wide except what a step says; keep
every output under one test folder, `~/lc-careamics-test/` (`%USERPROFILE%\lc-careamics-test\` on Windows); if a step
fails, record the exact error and go on with the next step; never claim a check passed unless you ran it. At the end,
write `~/lc-careamics-test/REPORT.md` and show it to me.

## 1. The computer

Record: OS and version, CPU, RAM, free disk, GPU (`nvidia-smi` on Windows/Linux, `system_profiler SPDisplaysDataType` on
macOS), NVIDIA driver version and the CUDA version it supports (the app's GPU build needs a driver for CUDA 12.8 or
newer).

## 2. Install the latest release

Download the installer for this platform from the latest release (`...-Windows-x86_64.exe`, `...-MacOSX-arm64.pkg`, or
`...-Linux-x86_64.sh`) into the test folder. Install it for the current user into `<test folder>/app`:

- Linux: `bash LabConstrictor-CAREamics-<version>-Linux-x86_64.sh -b -p <test folder>/app`
- macOS: `bash LabConstrictor-CAREamics-<version>-MacOSX-arm64.sh -b -p <test folder>/app` (the `.sh` asset; or run the
  `.pkg` by hand and note where it installed)
- Windows (cmd): `start /wait "" LabConstrictor-CAREamics-<version>-Windows-x86_64.exe /InstallationType=JustMe /S /D=<test folder>\app`

Then check, and record:
- `<app>/menuinst_debug.log`: which requirements file was installed (the line "NVIDIA GPU detected, installing GPU
  requirements" on Windows/Linux with an NVIDIA GPU; CPU requirements on macOS), "import successful", "Tools registered",
  "Post-install completed successfully";
- with the app's Python (`<app>/bin/python`, or `<app>\python.exe` on Windows):
  `python -c "import torch, careamics, labconstrictor_careamics as m; print(m.__version__, torch.__version__, careamics.__version__, torch.cuda.is_available(), getattr(torch.backends,'mps',None) and torch.backends.mps.is_available())"`
  — on an NVIDIA computer `torch.cuda.is_available()` must be True and torch must be a `+cu128` build; on Apple Silicon MPS
  must be True;
- `python -m labconstrictor_tools doctor` and `python -m labconstrictor_tools list` (9 tools expected).

## 3. Tool test cases

Clone the repository at the release tag into the test folder (`git clone --depth 1 --branch <version>
https://github.com/guijacquemet/LabConstrictor-CAREamics repo`). With the app's Python, from `repo/`:

```
python -m labconstrictor_tools test --module labconstrictor_careamics_lc_tools --cases lc_tests/cases.json
python -m labconstrictor_tools test --module labconstrictor_careamics_lc_tools --cases lc_tests/cases_example_data.json
```

Record each line (tool, status, seconds). Compare the training times with the CPU times in `docs/screenshots/README.md`
(the GPU should be much faster).

## 4. The notebooks on the full datasets, on the GPU

Do this headless with the app's Python, driving the notebooks' own steps exactly as the buttons do (the same calls as
`repo/tests/test_notebook_workflow.py`). Write a script `notebook_run.py` in the test folder that, for each algorithm:

1. creates `session = notebook.load_dependencies("n2v")` (then `"care"`) with `session.base_folder = <test folder>/notebooks`
   (forms are shown headless: patch `labconstrictor_careamics.notebook.forms.Form.show` to return the form, and the steps'
   `show_figure` to save each figure as a PNG in the test folder instead);
2. runs `download_example_data` with `download_full_dataset=True` (Zenodo 3713315: N2V, 9 MB; 3713330: CARE, 179 MB);
3. runs `training_parameters` with `model_name` `n2v_full` / `care_full`, **the notebook defaults** (100 epochs, patch 64,
   default advanced parameters) and `accelerator="auto"`; then `data_augmentation`, `pretrained_weights`,
   `prepare_training`, `start_training` (record the training time and the device line), `choose_qc_model`, `loss_curves`;
4. CARE: `quality_control` with `Test - Low SNR images` / `Test - High SNR images`; N2V: there is no ground truth in its
   dataset, so skip 5.2 for N2V;
5. `predictions` on the test images and `inspect_predictions`.

Each form's `.run()` returns True on success; record any False with the red message in its output.

**Quality checks (the important part):**
- CARE QC table (`models/care_full/Quality Control/QC_metrics_care_full.csv`): for each test image, is
  `Prediction v. GT mSSIM` higher than `Input v. GT mSSIM`, and `Prediction v. GT PSNR` higher than `Input v. GT PSNR`? Report
  the numbers. A model that does not beat its input on this dataset after 100 epochs on the full data points to a problem
  (normalisation, patches or loss) — say so plainly; do not try to fix it. Baseline measured on a CPU (2026-12-01, full
  dataset, notebook defaults but 30 epochs, seed 42): 23.tif mSSIM 0.308 vs input 0.167, PSNR 20.26 vs 18.76; 24.tif
  mSSIM 0.352 vs 0.295, PSNR 20.11 vs 19.80. 100 epochs on the GPU should do at least as well.
- N2V: look at the 6.2 figure and the loss curves: is the prediction visibly less noisy than the input with the cell
  structures kept? Is the validation loss decreasing?
- The model folders contain `weights_best.ckpt`, `weights_last.ckpt`, `careamics.yaml`, `<name>_BMZ.zip`,
  `<name>_training_report.pdf`, `Quality Control/training_evaluation.csv`, and for CARE the QC maps, CSV and PDF.

Then also open each notebook in the app's JupyterLab (`<app>/bin/jupyter lab`, or the desktop shortcut), run the first
cells by hand and confirm that the forms show, the code is hidden, and nothing errors. Take a screenshot of the
parameters form and of the 5.2 QC figure if you can.

## 5. Fiji and napari (only if they are installed here, or if I agree that you install them)

- napari: in the Python you start napari from, install `napari[pyqt6]` and the LabConstrictor napari plugin from its latest
  release tag (https://github.com/CellMigrationLab/LabConstrictor-napari/releases); open napari, Plugins > LabConstrictor
  tools, choose LabConstrictor-CAREamics.
- Fiji: put `labconstrictor-fiji-<tag>.jar` from https://github.com/CellMigrationLab/LabConstrictor-Fiji/releases into
  the `plugins/` folder of Fiji (`Fiji.app/plugins/`, or `Fiji/plugins/` in the current Linux download), restart, Plugins > LabConstrictor > LabConstrictor Tools.

In each host, with images from `<test folder>/notebooks/data`: run *Train Noise2Void* on the open N2V training image
(20 epochs) and confirm it returns the denoised image and the loss table and that the progress moves; *Denoise / restore
image* with the model `models/n2v_full`; *Train CARE* on the two CARE training folders (20 epochs); *Quality control on a
folder* with `models/care_full`; press Cancel during a training and confirm it stops within a few seconds and keeps the
weights. If a person must click, tell me exactly what to click and wait for me.

## 6. Report

`REPORT.md`: the computer; each step with PASS / FAIL / NOT RUN and the evidence (log lines, numbers, file paths); the
training times (GPU) next to the CPU times of `docs/screenshots/README.md`; the CARE QC numbers and your verdict on the
quality; anything that did not behave as the README and the notebooks say. Keep it factual and short.
