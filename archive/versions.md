# Releases and recovery

## Official release 1.0

The official release is tagged `v1.0.0`. Download the recovery ZIP and compare its SHA-256 with the value in the release notes. It contains the Git bundle, the official Reacher checkpoint and model definition, and the tested Windows CPU environment lock. [Release notes](https://github.com/edwardwwwy/JEPA-Temporal-Representations/releases/tag/v1.0.0) · [Download lewm-1.0-recovery.zip](https://github.com/edwardwwwy/JEPA-Temporal-Representations/releases/download/v1.0.0/lewm-1.0-recovery.zip)

Extract the ZIP. With Python 3.13 and Git installed, run the following command from the extracted directory. The script verifies the files against the package manifest, restores the bundled tag into a new directory and installs the model assets in the checkout.

```sh
python restore.py lewm-restored
```

Open `lewm-restored/Notebook/EN_Showcase.html` for offline reading. To run the notebook, activate a fresh Python 3.13 virtual environment and run these commands. Installing dependencies requires access to a package index or an existing local wheel cache.

```sh
cd lewm-restored
python -m pip install -r stage1/requirements.txt
python -m jupyterlab Notebook/EN_Showcase.ipynb
```

The package's `RESTORE.md` identifies the exact commit and annotated tag. An existing clone with a local `v1.0.0` that still points to the old preview can fetch the preview under its new name and then update its local release tag.

```sh
git fetch origin tag portfolio-preview
git fetch origin +refs/tags/v1.0.0:refs/tags/v1.0.0
```

## Historical snapshots

| Snapshot | Package and commit |
|---|---|
| [Portfolio preview](https://github.com/edwardwwwy/JEPA-Temporal-Representations/releases/tag/portfolio-preview) | [lewm-portfolio-preview-recovery.zip](https://github.com/edwardwwwy/JEPA-Temporal-Representations/releases/download/portfolio-preview/lewm-portfolio-preview-recovery.zip) restores [0123afb](https://github.com/edwardwwwy/JEPA-Temporal-Representations/tree/0123afb28c1a522aef1e5d1810edb424ee557254). Its historical bundle retains the name `v1.0.0` used at the time. |
| [Archived bilingual research edition](https://github.com/edwardwwwy/JEPA-Temporal-Representations/releases/tag/v2.0.0) | `lewm-v2.0-final-recovery.zip` restores [74c9dc0](https://github.com/edwardwwwy/JEPA-Temporal-Representations/tree/74c9dc0952d7718e53f3d34ab0a027a16f799e72) under its historical `v2.0.0` tag. |
| Earlier checkpoint of the bilingual edition | `lewm-v2.0-recovery.zip` on the same archived release restores [db7275b](https://github.com/edwardwwwy/JEPA-Temporal-Representations/tree/db7275b5c1b8627f60640a2a1492e4be41d23f0c), with original annotated tag object `0cf399e1e81188a7acdd91c4ad34f3be4fe0713d`. The [checkpoint inventory](v2-checkpoint.json) lists its original attachments and hashes. |

Use each historical ZIP's own instructions in a separate directory to preserve its original tag names.
