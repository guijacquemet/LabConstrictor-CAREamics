# LabConstrictor-CAREamics 0.0.5: what testers should check by hand

Install the [0.0.5 release](https://github.com/guijacquemet/LabConstrictor-CAREamics/releases/tag/0.0.5), Fiji with
LabConstrictor-Fiji v0.1.0-alpha.9, and napari with the LabConstrictor plugin (the
[Fiji](https://cellmigrationlab.github.io/LabConstrictor-Site/guides/fiji/) and
[napari](https://cellmigrationlab.github.io/LabConstrictor-Site/guides/napari/) guides). The example data are in
`example_data/` of the repository. For each item, note: OK, or what you saw (and a screenshot).

**Installer and app**
- The installer's last page says **0.0.5** (0.0.3 showed 0.0.2).
- Linux: the menu entry has its **purple icon** (it had none with 0.0.4). Windows and macOS: the shortcut opens JupyterLab with the Welcome notebook.
- Uninstall: the app and its menu entry are gone, and `~/LabConstrictor-CAREamics/` (your data) is still there.

**Notebooks**
- Section 1.3 shows **Where your files go**. Change the folder to another one, press *Use this folder*, and run 3.1. The example data go there. Open the other notebook: it starts in the folder you chose.
- Section 4.1 (Noise2Void) explains the patch counts ("64 tiles: 58 for training ... 6 (9.4 %) for validation, not augmented").
- Training (4.2) shows no red CAREamics information lines.
- Result files (TIFF, CSV, PDF) can be read by a colleague in a shared folder (Linux and macOS: mode `-rw-r--r--`, not `-rw-------`).

**Fiji (v0.1.0-alpha.9)**
- **Cancel window:** start *Train Noise2Void* with 50 epochs. A small window shows the progress. Click into another program, then press that window's **Cancel**: the run stops within seconds and the window closes.
- **Same file names:** open `01.tif` from both CARE training folders. *Train CARE on two open images* lists `01.tif` and `01.tif (2)`, and each can be chosen.
- **Cancel with no image open:** close every image, open *Train CARE on two open images*, press Cancel. The status bar says `LabConstrictor: cancelled`.
- **No 10 s wait:** after a run, the next form or the status bar comes back at once, and `~/.labconstrictor/logs/labconstrictor.log` has no line "the worker did not exit within 10 s".
- **Macro:** record a run with the Macro Recorder and play the macro. It runs without any dialog that waits for a click.

**napari**
- *Denoise / restore image*: the BioImage Model Zoo zip field is greyed out until *Model source* is set to the zip, then it is usable.
- Cancel during a training stops it within seconds.

**GPU computers only**
- The install log (`menuinst_debug.log` in the install folder) says "NVIDIA GPU utility detected, installing GPU requirements" on Windows, "NVIDIA GPU detected, installing GPU requirements" on Linux, and training in 4.2 says it uses the GPU.
