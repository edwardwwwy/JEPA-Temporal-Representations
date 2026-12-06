# Recovering the two milestones

| Edition | What to retrieve | How to recognise it |
|---|---|---|
| [V1.0 application edition](https://github.com/edwardwwwy/lewm-history-representation/releases/tag/v1.0.0) | Original `lewm-v1.0-recovery.zip` | `v1.0.0` at `0123afb28c1a522aef1e5d1810edb424ee557254` |
| [V2.0 bilingual research edition](https://github.com/edwardwwwy/lewm-history-representation/releases/tag/v2.0.0) | **`lewm-v2.0-final-recovery.zip`** | The bundle contains the formal `v2.0.0` tag. The exact commit and tag object are in the package's `RESTORE.md`. |
| Earlier working snapshot of V2 | Original `lewm-v2.0-recovery.zip` on the same V2 release | [Commit db7275b](https://github.com/edwardwwwy/lewm-history-representation/tree/db7275b5c1b8627f60640a2a1492e4be41d23f0c). Original annotated tag object `0cf399e1e81188a7acdd91c4ad34f3be4fe0713d`. |

## Restore the final V2 in a new directory

Download and extract the **final** recovery ZIP. The publication lists its SHA-256. The enclosed manifest records the hash for each file. From the extracted directory, use Git to check and restore the bundle.

```sh
git init lewm-restored
git -C lewm-restored bundle verify ../lewm-v2.0-final.bundle
git -C lewm-restored fetch ../lewm-v2.0-final.bundle tag v2.0.0
git -C lewm-restored checkout --detach v2.0.0
git -C lewm-restored rev-parse HEAD
```

Copy the extracted `local_inputs` directory into `lewm-restored/`. In the checkout, open any of the three HTML files for offline reading. For execution, use Python 3.13, install the packages in `stage1/requirements.txt` in a fresh virtual environment and open the corresponding Notebook from the root. The recovery package also supplies the exact package versions from the tested Windows CPU environment. Installing these packages requires an index or an existing local wheel cache. Optional simulator rendering and extraction from upstream recordings have their own [input requirements](../research/data/README.md).

## Restore the earlier work

Each older ZIP contains its own instructions and original Git bundle. Restore it into a **separate empty directory** to retain the tag as it was then. The old V2 ZIP and two original HTML attachments retain their original names and hashes. The [checkpoint inventory](v2-checkpoint.json) records the original release text, attachment IDs, SHA-256 values and tag object. An existing clone that cached the *earlier* V2 tag can retrieve the formal edition with the command below after preserving any local work. This explicitly updates that clone's local tag.

```sh
git fetch origin +refs/tags/v2.0.0:refs/tags/v2.0.0
```
