# Changelog

All notable changes to LabConstrictor-CAREamics. The per-notebook `notebooks/*/CHANGELOG.md` files are written by
the template's workflow at each release.

## [Unreleased]

## [0.0.7] - unreleased

### Fixed
- Windows: uninstalling while Jupyter (or a Napari or Fiji tool worker) was running left the app folder behind (0.4 to 4 GB:
  `python.exe`, its DLLs, `Lib`, `DLLs`, `Library`), because Windows cannot delete a file in use (template 0.1.47). The uninstall now
  stops the app's own running programs first, then removes the whole folder; notebook edits since Jupyter's last autosave are lost. To
  remove what 0.0.5 left: close Jupyter (or restart), then delete `%LOCALAPPDATA%\labconstrictor-careamics`. It holds only program
  files; notebooks, models and results are kept elsewhere.
- 0.0.6 was built without its version commit: the installed package, the notebooks and their install cell said 0.0.5.
  0.0.7 has its version in every place again.

### Changed
- Fiji: needs LabConstrictor-Fiji v0.1.0-alpha.11 (`host_requirements` of `labconstrictor-app.yaml`).

## [0.0.6] - 2026-12-04

### Changed
- Fiji: the form of a training tool (Train Noise2Void, Train CARE and their stack / two-image variants) no longer comes
  back after a training that completed; it still does after a failed or cancelled one, so a value can be fixed. Needs
  LabConstrictor-Fiji v0.1.0-alpha.11 (an older Fiji brings the form back as before).
- Installers use LabConstrictor-Tools v0.3.0-alpha.6 (template 0.1.46), which adds `@tool(run_again=False)`.
- Fiji v0.1.0-alpha.11 also fixes replaying a recorded macro, which failed with `Unrecognized command: "LabConstrictor"`.
  Delete the extra `run("LabConstrictor", ...)` lines from macros recorded with an older Fiji plugin.
- Notebooks, section 1.3: PyTorch's red import notice "triton not found; flop counting will not work for triton
  kernels" (CUDA builds, always on Windows) is no longer shown. It concerns a PyTorch feature this app does not use.

### Fixed
- Windows: "Installed apps" listed the app twice, and after an uninstall an entry "LabConstrictor-CAREamics 0.0.5
  (Python 3.12 64-bit)" stayed, whose uninstaller was gone (template 0.1.45). The installer now writes one entry, named
  LabConstrictor-CAREamics, and the uninstaller removes it. A computer that had 0.0.5 keeps the stale entry: remove it
  as the template's `.tools/docs/migration_0_1_45.md` says, or with Registry Editor under
  `HKEY_CURRENT_USER\Software\Microsoft\Windows\CurrentVersion\Uninstall`.

## [0.0.5] - 2026-12-02

### Changed
- Installers use LabConstrictor-Tools v0.3.0-alpha.5 (template 0.1.43): the tool worker leaves within 3 s of a run's end.
  In Fiji every run used to wait 10 s, then kill the worker (exit 137), which the Ubuntu GPU test of 0.0.4 found.
- Fiji: needs LabConstrictor-Fiji v0.1.0-alpha.9: a small Cancel window while a tool runs (Esc worked only while a Fiji
  window had the focus), macro runs open no dialog that waits for a click, and an image box stays tied to the window it
  named.

### Added
- Section 1.3 of both notebooks: the folder that relative paths start from can be changed (default
  `~/LabConstrictor-CAREamics/`), is created, and is remembered for the next notebook. The README says that uninstalling
  the app keeps it.

### Fixed
- Results (TIFF, CSV, PDF, JSON, `careamics.yaml`, training history) were readable by their owner only (`0600`), because
  they are written to a temporary file first. They now get the mode of a newly created file (`0644` with the usual
  umask), so a shared lab folder can read them.
- Section 4.1 said "Number of patches: 470 — training: 464, validation: 6" for 10 % validation, which looked like a
  wrong split. The split is right (6 of 64 tiles, before augmentation); the line now also gives the tiles: "64 tiles:
  58 for training, rotated and flipped 8× into 464 patches; 6 (9.4 %) for validation, not augmented".
- Linux installer: the menu entry had no icon, because menuinst 2.5.2 writes its `Icon=` line unrendered
  (conda/menuinst#535). `environment.yaml` now excludes menuinst 2.5.2.

## [0.0.4] - 2026-12-01

### Changed
- Fiji: needs LabConstrictor-Fiji v0.1.0-alpha.8, where the two images of a CARE training pair that share a file name
  (`01.tif` from two folders) can each be chosen, and Cancel on a form with no image open ends the command.

### Fixed
- The version of the package, the notebooks and the installer's last page is the release version again (0.0.3 showed
  0.0.2), and the Colab notebooks install the package of this release. The installer's last line is on one line, so that
  the release workflow updates it.

## [0.0.3] - 2026-12-01

### Changed
- Smaller CPU installers: CPU builds install PyTorch from its CPU index, without the CUDA libraries (LabConstrictor
  template 0.1.41).
- The CAREamics source code (https://github.com/CAREamics/careamics) and documentation (https://careamics.github.io) are
  linked in the README, the App Centre description and the PDF reports (the notebooks already linked both).
- App Centre: icon and screenshots in `labconstrictor-app.yaml`.
- The notebooks show only their own messages: CAREamics' information lines and statistics progress bar, and
  Lightning's data-loader advice, no longer fill the training and QC cells in red (warnings and errors still show).
- `docs/screenshots/notebook/`: both notebooks run in the app's JupyterLab on the example datasets; four of them in the
  App Centre. `docs/testing/LOCAL_GPU_TEST_PROMPT.md`: a prompt to test a release on a computer with a GPU.

## [0.0.2] - 2026-12-01

### Added
- Installer and shortcut images: a variation of the ZeroCostDL4Mic U-Net hourglass (MIT) filled with noisy and
  CARE-restored pixels of the cellbio-ai-guide denoising image (CC BY 4.0); credits in `app/logo/README.md`.
- `docs/screenshots/`: the end-to-end test of 0.0.1 (installer, notebooks, napari and Fiji on the example data);
  `lc_tests/cases_example_data.json`, tool cases on the example data.

### Fixed
- Cancel now stops *Denoise / restore image* (and every restore) on one very large image: planes taller than 1216
  rows are predicted in strips of 1024 rows (with 96 rows of context), with progress and Cancel between strips.

## [0.0.1] - 2026-12-01 — first version (port of ZeroCostDL4Mic Noise2Void 2D 1.16.2 and CARE 2D 1.15.3)

### The port

- Two notebooks, `Noise2Void_2D_CAREamics` and `CARE_2D_CAREamics`, generated from the upstream notebooks
  (`tests/reference/`) by `tools/build_notebooks.py`: same sections, same text (edits below), same parameter names
  and defaults (`tests/test_notebooks.py` checks every `#@param`). They run in JupyterLab (LabConstrictor installer)
  and on Google Colab.
- **CAREamics 0.3.5 (PyTorch) replaces n2v 0.3.2 / csbdeep 0.7 (TensorFlow 2.12).** GPU: NVIDIA on Windows and
  Linux, Apple Silicon (MPS); new `accelerator` field (`auto` by default).
- The code lives in the `labconstrictor_careamics` package (MorphoBricks rules), also used by the Fiji and napari
  tools and by a command line (`python -m labconstrictor_careamics`).
- Fiji and napari tools: *Denoise / restore image*, *Denoise / restore a stack*, *Denoise / restore a folder*, *Train
  Noise2Void* (on the open image or a folder; the open image is returned denoised), *Train Noise2Void on a stack*,
  *Train CARE* (two folders), *Train CARE on two open images*, *Quality control on a folder*, *Check this
  installation*. Training reports progress and stops on Cancel within a batch, keeping the weights saved so far.
- Section 3.1: a new cell gives the lab's example datasets (Zenodo 3713315 and 3713330): a small shipped subset that
  works offline, or the full dataset (checked by size and MD5).
- Noise2Void: new options N2V2 (`Use_N2V2`) and structN2V (`struct_n2v_axes`, `struct_n2v_span`), off by default.

### Differences in results (framework)

- Models trained here are PyTorch models: a model folder (`weights_best.ckpt`, `weights_last.ckpt`, `careamics.yaml`)
  and a BioImage Model Zoo zip (`<model_name>_BMZ.zip`, now also for CARE). TensorFlow ZeroCostDL4Mic models (`.h5`)
  cannot be loaded (refused with a message).
- CAREamics U-Nets use 3 × 3 convolutions (upstream: 3 × 3 for Noise2Void, 5 × 5 for CARE).
- CARE is trained with a mean absolute error loss (csbdeep: probabilistic Laplace loss), and images are normalised
  with the training set's mean and standard deviation, stored in the model (csbdeep: per-image percentiles), so that
  the BMZ zip restores images identically everywhere.
- Noise2Void pixel manipulation: CAREamics' `uniform` replacement excludes the masked pixel itself (n2v:
  `uniform_withCP`). Masked-pixel percentage (0.198 %), neighbourhood (radius 5), depth 2, 32 channels, batch norm,
  Adam with ReduceLROnPlateau (factor 0.5, patience 10) are kept.
- CARE early stopping is disabled, as upstream (CAREamics would stop after 3 epochs without improvement).

### Bugs of upstream fixed (each with a test)

- QC: **NRMSE** is now the root mean squared error of the normalised images; upstream reported
  `sqrt(mean(|gt - x|))` under that name (owner decision; `metrics.upstream_nrmse` gives the old value).
- Patch size rounding to a multiple of 8 dropped 8 pixels too many (70 became 56; now 64).
- Noise2Void: with custom advanced parameters, `number_of_steps` 0 trained 0 steps (now automatic, as CARE).
- Noise2Void: validation patches were taken from the augmented list, so rotated copies of validation tiles were
  trained on; patches are now split before augmentation (seeded).
- `number_of_steps` larger than one pass over the patches now repeats the patches (as n2v and csbdeep cycled), since
  CAREamics can only shorten an epoch.
- Model folders were deleted without asking at section 4.1; now only with `overwrite_existing_model`.
- Only TIFF files are read, in sorted order (other files stopped QC and prediction; the QC figure showed an arbitrary
  "last" image); prediction no longer walks sub-folders while writing every result into one folder.
- A stack while `Data_type` is `Single_Images` (or the reverse) is refused with a message.
- Noise2Void: the QC report no longer fails when section 5.1 was not run.
- CARE: the training report no longer needs two training images; the install cell restarts the runtime as section
  1.2 says; `max_image_shear` is used (Augmentor shear was fixed at 20°); `rawdata.npz` is no longer left in the
  parent folder.
- Reports: the full version is printed (upstream printed `v 1`); any GPU is named (upstream: only "Tesla").
- Section 6.2 shows any image of the results and any plane of a stack (upstream: a random image, plane 1, which
  failed on one-plane stacks; CARE could not show stacks).

- Images of any size are predicted (always in tiles, which CAREamics pads, as csbdeep did); whole-image prediction
  refused sides that are not a multiple of 8.
- A model folder that is, contains or lies inside the training data (or the pretrained model) is refused before
  `overwrite` deletes anything.
- Reports accept any characters in paths and names (characters the PDF fonts lack are written as `?`).
- Interrupting training (kernel ■ in the notebook, Cancel in Fiji/napari) keeps the best and last weights and the
  history saved so far; training (4.2) and the loss plot (5.1) run as soon as their cell runs.
- Model names shorter than 5 characters no longer make the BioImage Model Zoo export fail; the training report is
  written before the export, and an export failure is reported on its own.
- Sections 5 and 6 refuse a model of the other notebook's algorithm and, with `Use_the_current_trained_model`, a
  model folder not trained in this session.
- Upstream's `#@markdown` instructions of each code cell are shown in its form; help texts are visible lines (Colab's
  ipywidgets 7.7 has no tooltips).
- Colab: the app's package is installed without its installer requirements (`--no-deps`), so Colab's PyTorch,
  ipywidgets and pandas are kept; running the install cell again does not reinstall.

### Text changes (listed in `tools/build_notebooks.py`)

- CAREamics is named and cited in the introduction of both notebooks.
- CARE 2D: the documented defaults (50 epochs, patch size 128) are corrected to those its code used (100, 64).
- Noise2Void 2D: "see 4.3." points to section 5 (there is no section 4.3).
- CARE 2D: "Data augmentation is performed here by Augmentor" now says the Augmentor operations are reimplemented
  with scikit-image (Augmentor is still cited).
- Notes for JupyterLab users after the Colab-only passages, and notes on the port (pretrained models, model folder,
  NRMSE) after the sections they concern.
