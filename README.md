# LabConstrictor-CAREamics

Denoise and restore microscopy images with **Noise2Void** and **CARE**, running on
[CAREamics](https://careamics.github.io) (PyTorch): train your own model, check its quality, export it to the
BioImage Model Zoo and restore your images, from a notebook (locally or on Google Colab) or directly in **Fiji and
napari**.

LabConstrictor-CAREamics is the [LabConstrictor](https://github.com/CellMigrationLab/LabConstrictor) version of the
[ZeroCostDL4Mic](https://github.com/HenriquesLab/ZeroCostDL4Mic) Noise2Void 2D (v1.16.2) and CARE 2D (v1.15.3)
notebooks: the same text, the same steps and parameters, the same output files, with the code moved into the
`labconstrictor_careamics` Python package and TensorFlow replaced by CAREamics. What changed, and every bug fixed on
the way, is listed in the [CHANGELOG](CHANGELOG.md).

**CAREamics:** source code [github.com/CAREamics/careamics](https://github.com/CAREamics/careamics), documentation
[careamics.github.io](https://careamics.github.io). This app uses careamics 0.3.5.

## How to Download and Install LabConstrictor-CAREamics?

The installer would only be available once LabConstrictor-CAREamics developer has created a release.
Please, go to [this page](.tools/docs/download_executable.md) and check if the installing instructions are there.
In case there is no documentation there, please [create an issue](https://github.com/guijacquemet/LabConstrictor-CAREamics/issues) asking the developer to create a release.

Installers: Windows x86_64, macOS Apple Silicon, Linux x86_64. Training uses an NVIDIA GPU (Windows, Linux) or
Apple Silicon's GPU when there is one, otherwise the CPU (slow: train on Colab if you need speed). A model trained
anywhere works everywhere.

## Use it

- **Notebooks** (from the app's Welcome page, or on Colab:
  [Noise2Void 2D](https://colab.research.google.com/github/guijacquemet/LabConstrictor-CAREamics/blob/main/notebooks/Noise2Void_2D/Noise2Void_2D_CAREamics.ipynb),
  [CARE 2D](https://colab.research.google.com/github/guijacquemet/LabConstrictor-CAREamics/blob/main/notebooks/CARE_2D/CARE_2D_CAREamics.ipynb)):
  follow sections 1 to 6. Section 3.1 gives a small example dataset even offline (from the lab's Zenodo records
  [3713315](https://doi.org/10.5281/zenodo.3713315) and [3713330](https://doi.org/10.5281/zenodo.3713330)).

  **Where your files go.** In the installed app, a relative path (`data/...`, a model name, `results`) starts from the
  folder shown in section 1.3, `~/LabConstrictor-CAREamics/` by default. Change it there (for example to a shared lab
  folder); the next notebook starts from the folder you chose last. On Colab it is `/content`. Uninstalling the app
  keeps this folder and everything in it: it holds your data and models.
- **Fiji and napari** (with the LabConstrictor plugin of each): pick *LabConstrictor-CAREamics* and a tool.

  | Tool | What you get |
  |---|---|
  | Denoise / restore image | the open image restored with your model folder or a CAREamics BioImage Model Zoo zip |
  | Denoise / restore a stack | every plane of the open time-lapse or Z-stack restored (Cancel between planes) |
  | Denoise / restore a folder | section 6.1 of the notebooks for every image (or stack) of a folder |
  | Train Noise2Void | a Noise2Void model trained on the open image (returned denoised) or on a folder |
  | Train Noise2Void on a stack | a Noise2Void model trained on every plane of the open stack (returned denoised) |
  | Train CARE | a CARE model trained on two folders of paired images |
  | Train CARE on two open images | a CARE model trained on an open low/high-quality pair (the low one returned restored) |
  | Quality control on a folder | section 5.2 of the notebooks: SSIM, NRMSE and PSNR table and maps |
  | Check this installation | memory, disk, GPU and PyTorch of the app |

- **Command line**: `python -m labconstrictor_careamics train-n2v|train-care|predict|qc ...`.

## Credits

**Please cite the method you use:** Krull A., Buchholz T.-O., Jug F. *Noise2Void — Learning Denoising From Single
Noisy Images*. CVPR 2019, [doi:10.1109/CVPR.2019.00223](https://doi.org/10.1109/CVPR.2019.00223); or Weigert M. et
al. *Content-aware image restoration: pushing the limits of fluorescence microscopy*. Nature Methods 15, 1090–1097
(2018), [doi:10.1038/s41592-018-0216-7](https://doi.org/10.1038/s41592-018-0216-7); and CAREamics
([github.com/CAREamics/careamics](https://github.com/CAREamics/careamics), [careamics.github.io](https://careamics.github.io)).

Please also cite ZeroCostDL4Mic, the notebooks this app is built on: von Chamier L., Laine R. F. et al.
*Democratising deep learning for microscopy with ZeroCostDL4Mic*. Nature Communications 12, 2276 (2021),
[doi:10.1038/s41467-021-22518-0](https://doi.org/10.1038/s41467-021-22518-0); and LabConstrictor, which packages it:
Hidalgo-Cenalmor I. et al., [doi:10.48550/arXiv.2603.10704](https://doi.org/10.48550/arXiv.2603.10704).

## Documentation for LabConstrictor-CAREamics's Developers

- How the code is organised and the rules it follows (MorphoBricks code standard): [AGENTS.md](AGENTS.md).
- Checks before a pull request: `python tools/check.py` (tests, shared code rules, Ruff). The notebooks are
  generated: `python tools/build_notebooks.py`. The Fiji / napari tools:
  `labconstrictor-tools test --module labconstrictor_careamics_lc_tools --pythonpath src --cases lc_tests/cases.json`.
- The plan, its audit and its decisions: [docs/plan.md](docs/plan.md).
- Internal documentation on how to upload notebooks or create executables is available in the [.tools/docs](.tools/docs/README.md) folder.
