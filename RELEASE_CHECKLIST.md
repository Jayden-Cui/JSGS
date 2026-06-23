# ABCGS Public Release Checklist

This checklist separates private conference submission preparation from the future public code release.

## Before Making The Repository Public

- Confirm the current conference anonymity policy and release timing.
- Remove all manuscript drafts, review notes, downloaded papers, and private experiment outputs.
- Replace `ABCGS_current_validated.py` with a clean entry point such as `train.py` or `train_abcgs.py`.
- Package local dependencies or document exact external installation steps.
- Add an `environment.yml` or pinned installation script.
- Add one-command smoke tests on a small public scene.
- Add final quantitative tables, evaluation commands, and expected metrics.
- Add the accepted paper link, project page link, and final citation metadata.
- Finalize the license after checking third-party code provenance.

## Current Private Snapshot

- Purpose: reserve the GitHub project name and prepare a top-conference-style code release.
- Visibility: private.
- Public readiness: not yet complete.
