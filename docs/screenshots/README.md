# End-to-end test of release 0.0.1 (2026-12-01)

The Linux installer of release [0.0.1](https://github.com/guijacquemet/LabConstrictor-CAREamics/releases/tag/0.0.1)
was installed in batch mode (`bash LabConstrictor-CAREamics-0.0.1-Linux-x86_64.sh -b -p <prefix>`) on Linux x86_64,
CPU only, then tested with the lab's example datasets (Zenodo 3713315 for Noise2Void, 3713330 for CARE: the subsets in
`example_data/`).

| Check | Result |
|---|---|
| Installer, post-install (requirements lock, package, Tools v0.3.0a4, import check, tool registration) | passed |
| `labconstrictor-tools doctor` | 9 tools, schema current |
| `lc_tests/cases.json` (16 cases) and `lc_tests/cases_example_data.json` (real data) with the installed app | all passed |
| Both installed notebooks executed with the app's Jupyter kernel; every form step clicked (training, QC, prediction) | no error |
| napari 0.10.0 + napari-labconstrictor v0.1.0-alpha.5, UI audit (`tests/ui_audit.py`) on the real-data cases | 9 of 9 tool runs passed (45 checks pass; 4 fail because the audit clicks the greyed-out `model_zip` button, which is enabled only for "BioImage Model Zoo zip") |
| Fiji (latest) + labconstrictor-fiji v0.1.0-alpha.7 jar, UI audit on the real-data cases | 9 of 9 tool runs passed (40 checks pass; 13 host-side fails: the audit does not know the jar's "< Back" button, the second of two image boxes reads back as the first, the cancel status wording) |

## napari

| | |
|---|---|
| ![Train Noise2Void](napari_train_noise2void.png) | Train Noise2Void on the open paxillin-GFP image (5 epochs, CPU): the denoised layer, the loss table |
| ![Train CARE on two open images](napari_train_care_on_images.png) | Train CARE on an open low/high SNR Lifeact-RFP pair: the restored image |
| ![Restore a stack](napari_restore_stack.png) | Denoise / restore a stack (two test images) |
| ![Quality control](napari_quality_control.png) | Quality control on the CARE test pair |
| ![Check this installation](napari_check_installation.png) | Check this installation |

## Fiji

| | |
|---|---|
| ![Train Noise2Void form](fiji_train_noise2void_form.png) | The Train Noise2Void form |
| ![Train Noise2Void](fiji_train_noise2void.png) | Its result: denoised (left), raw (right), loss table |
| ![Train CARE on two open images](fiji_train_care_on_images.png) | Train CARE on two open images |
| ![Restore a stack](fiji_restore_stack.png) | Denoise / restore a stack |
| ![Quality control](fiji_quality_control.png) | Quality control table |

Not covered here: Windows and macOS installers, NVIDIA and Apple GPUs, Google Colab, QuPath (not a declared host).
