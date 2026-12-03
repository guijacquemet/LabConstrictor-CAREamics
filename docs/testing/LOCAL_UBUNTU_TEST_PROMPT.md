# Prompt: test the latest LabConstrictor-CAREamics on Ubuntu, with Fiji and napari

Paste everything below the line into Claude Code on an Ubuntu desktop computer (a real screen, not a server). It
installs the latest release the way a user does, checks the installer and the app, then tests the Fiji and napari
tools with the lab's example data. Some steps need a person to click: Claude says what to click and waits. It changes
nothing in the repository and installs nothing system-wide without asking.

---

You are testing the latest release of the LabConstrictor app **LabConstrictor-CAREamics** on this Ubuntu computer, as
a user would install and use it. The app ports the ZeroCostDL4Mic Noise2Void 2D and CARE 2D notebooks to CAREamics
(PyTorch) and gives Fiji and napari tools. Repository: https://github.com/guijacquemet/LabConstrictor-CAREamics (read
`README.md`, `AGENTS.md` and `docs/screenshots/README.md` first). Latest release:
https://github.com/guijacquemet/LabConstrictor-CAREamics/releases/latest

Rules:
- Do not edit the repository or push anything.
- Do not use `sudo` or install anything system-wide without asking me first.
- Keep every file under `~/lc-careamics-test/`.
- If a step fails, record the exact error and go on with the next step.
- Never write that a check passed unless you ran it and saw the result.
- When a step needs a click, tell me exactly what to click and what to look for, then wait for my answer.
- At the end, write `~/lc-careamics-test/REPORT.md` and show it to me.

## 1. The computer

Record:
- the Ubuntu version (`lsb_release -a`), the desktop (`echo $XDG_CURRENT_DESKTOP`) and the display server
  (`echo $XDG_SESSION_TYPE`);
- the CPU, the RAM and the free disk space;
- the GPU (`nvidia-smi`, if present) and its driver version.

## 2. Install the latest release, as a user

1. Find the latest tag with `curl -s https://api.github.com/repos/guijacquemet/LabConstrictor-CAREamics/releases/latest`.
   Download `LabConstrictor-CAREamics-<tag>-Linux-x86_64.sh` from that release into the test folder.
2. Ask me whether to install it interactively. If yes, I run it myself: `bash LabConstrictor-CAREamics-<tag>-Linux-x86_64.sh`.
   Otherwise, install it in batch mode: `bash LabConstrictor-CAREamics-<tag>-Linux-x86_64.sh -b -p ~/lc-careamics-test/app`.
3. Record:
   - the installer's last line, which must name the same version as the tag (0.0.3 named 0.0.2: that was a bug);
   - the size of the installed folder.
4. In `<app>/menuinst_debug.log`, find:
   - which requirements were installed: "NVIDIA GPU detected, installing GPU requirements", or the CPU requirements
     without an NVIDIA GPU;
   - "import successful";
   - "Tools registered";
   - "Post-install completed successfully".
5. With the app's Python (`<app>/bin/python`), run:
   `python -c "import torch, careamics, labconstrictor_careamics as m; print(m.__version__, torch.__version__, careamics.__version__, torch.cuda.is_available())"`.
   The package version must equal the tag. torch must be `+cpu` without an NVIDIA GPU, or `+cu128` with one, and then
   `torch.cuda.is_available()` must be True.
6. Run `python -m labconstrictor_tools doctor` and `python -m labconstrictor_tools list`. Expect 9 tools, the app's
   version equal to the tag, and the needs line `napari >= 0.1.0-alpha.5; Fiji >= 0.1.0-alpha.8`.
7. Check the desktop integration, which only a real desktop can show:
   - Is there an application menu entry or shortcut for the app?
   - Does it open JupyterLab in the browser with the Welcome notebook and both notebooks?

   Ask me to look, and record what I say.

## 3. The app's own tool tests

Clone the repository at the release tag into the test folder:
`git clone --depth 1 --branch <tag> https://github.com/guijacquemet/LabConstrictor-CAREamics repo`.

From `repo/`, run both test files with the app's Python, and record each line (tool, status, seconds):
- `python -m labconstrictor_tools test --module labconstrictor_careamics_lc_tools --cases lc_tests/cases.json`
- `python -m labconstrictor_tools test --module labconstrictor_careamics_lc_tools --cases lc_tests/cases_example_data.json`

The FAILED lines that the cases expect (refusals) count as passes: the summary line says how many failed.

## 4. The notebooks, by hand (short)

Open the Noise2Void 2D notebook in the app's JupyterLab. Ask me to run sections 1 to 3.1 (example data) and 3.2
(parameters, 5 epochs), then 4.1 and 4.2. Check:
- the code cells are hidden;
- the forms show;
- training prints only the notebook's own lines, with no red CAREamics information lines;
- it ends with the BioImage Model Zoo zip line.

Record the training time.

## 5. napari

1. Install napari and the LabConstrictor napari plugin exactly as the napari guide says:
   https://cellmigrationlab.github.io/LabConstrictor-Site/guides/napari/
   Use a separate virtual environment in the test folder, not the app's Python. Record every command, and anything in
   the guide that was wrong or unclear.
2. Start napari, then Plugins > LabConstrictor tools, and choose LabConstrictor-CAREamics. Ask me to do this and to say
   what the panel shows.
3. Tell me, step by step, to:
   - open `repo/example_data/Noise2Void (2D)/Training/` (one image), run *Train Noise2Void* (5 epochs), and confirm
     the progress moves, the denoised image and the loss table appear, and the model folder is written;
   - run *Denoise / restore image* on a test image with that model folder;
   - in *Denoise / restore image*, switch the model source to "BioImage Model Zoo zip" and check that the zip field
     becomes usable, then switch back and check that it greys out again;
   - press Cancel during a training (20 epochs), and confirm it stops within a few seconds.

## 6. Fiji

1. Install Fiji (latest, from https://fiji.sc, into the test folder) and the LabConstrictor Fiji plugin exactly as the
   Fiji guide says: https://cellmigrationlab.github.io/LabConstrictor-Site/guides/fiji/
   It must be version v0.1.0-alpha.9 or newer (the app needs it). Record anything in the guide that was wrong or unclear.
2. Start Fiji, then Plugins > LabConstrictor > LabConstrictor Tools..., choose LabConstrictor-CAREamics, and tell me
   each step to:
   - *Train Noise2Void* on the open N2V training image (5 epochs): the progress shows in the Log window, and the
     denoised image and the loss table appear;
   - **the Cancel window (new in alpha.9):** start *Train Noise2Void* with 50 epochs. A small window titled with the tool's
     name must show its latest progress line. Click into another program so that no Fiji window has the focus, then press
     that window's **Cancel**: the run must stop within a few seconds, and the window must close. Record what you saw;
   - **two images with the same name (fixed in alpha.8):** open both `01.tif` files, from
     `repo/example_data/CARE (2D)/Training - Low SNR images/` and `.../Training - High SNR images/`. Start *Train CARE
     on two open images*. Each image box must list `01.tif` and `01.tif (2)`, and each entry must be selectable. Choose
     the low SNR one as source and the high SNR one as target (check which is which with Image > Show Info), run 5
     epochs, and confirm that it completes;
   - **Cancel with no image open (fixed in alpha.8):** close every image, start *Train CARE on two open images*, and
     press Cancel on the form. The status bar must say `LabConstrictor: cancelled`, nothing must run, and the Log must
     say nothing was run;
   - *Quality control on a folder* with the CARE model and the two test folders: the QC table appears;
   - press Esc during a training (20 epochs), with a Fiji window focused, and confirm it stops within a few seconds;
   - **no 10 s wait after a run:** in `~/.labconstrictor/logs/labconstrictor.log`, there must be no line "the worker did not
     exit within 10 s" (the app ships labconstrictor-tools 0.3.0a5).

## 7. Report

Write `REPORT.md` with:
- the computer;
- each step with PASS, FAIL or NOT RUN and the evidence: log lines, versions, numbers, file paths, and what I saw on
  screen;
- the training times;
- anything that did not behave as the README, the notebooks or the two guides say.

Keep it factual and short. Then ask me whether to uninstall: `<app>/uninstall.sh`, then check that the menu entry is gone.
