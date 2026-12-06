# Visual history and motion in LeWorldModel

A single image can show the position of a robot arm without revealing which way it is moving. LeWorldModel, a joint-embedding predictive architecture (JEPA), encodes each image separately. Its predictor uses three frame encodings and the corresponding motor commands to forecast the next encoding.

This undergraduate project examines how visual history affects **what an encoder learns to retain** and **what a trained predictor can carry forward**. In the Reacher arm simulator, the predictor tracked the difference between the image encodings of two possible futures for a second, even as its average error on the individual paths grew.

[English research notebook](LeWorldModel_showcase.ipynb) · [Read offline with figures](https://github.com/edwardwwwy/lewm-history-representation/releases/download/v2.0.0/research-showcase-en.html)

## Two futures from the same pose

![Two simulated Reacher trajectories. Their earlier camera frames differ, their current frames are identical, and the last column shows the next observation.](figures/paired-motion.png)

*Each row follows one motion. In the third column the images are pixel-identical, but the shoulder angular velocities differ. Both arms receive the same commands. The predictor can distinguish them only from the earlier images.*

Across 64 pairs from 32 source trajectories, the frozen model predicted five steps from the initial three images and known actions. At each step, subtracting one branch’s encoding from the other gave a 192-dimensional difference vector for comparison with the model’s prediction. [Paired-motion design](research/reacher_motion_protocol.md) · [Rollout protocol](research/reacher_rollout_protocol.md)

![Left: how closely joint-angle and visual-code differences retain their initial direction. Right: how well the model predicts the visual-code difference with initial or refreshed observations.](figures/latent-evolution.png)

*Left.* Between 0.2 and 1.0 s, the direction of the joint-angle difference barely changed (pooled cosine 0.998). The visual-code difference turned (0.111). A separate rendering check found that moving the same joint offset to another pose also changed which pixels responded.

*Right.* At one second, the open-loop predictor reduced the pooled squared error on the difference by **90.7%** relative to predicting identical futures. In 14 of 64 pairs it did no better than that baseline. The score reflects both the size and direction of that difference. It can remain high when the two predictions drift together. The test covers one Reacher checkpoint, camera and motion intervention.

## Does training with history change the frame encoder?

In the oscillator images, both position and velocity are visible, but the encoder can retain only one scalar. With a 60° rotation per step, energy is easier to predict linearly from one reading. With two successive readings, position has the lower prediction error. With an encoder trained on unlabelled images, extending history from one frame to two shifted the learned feature from energy towards signed phase information in **two of four** matched initialisations. One of the other seeds produced a threefold angular pattern under both histories. [Oscillator experiment](capacity/pixel_protocol.md) · [Angular analysis](capacity/pixel_symmetry_protocol.md)

The effect was harder to establish in Reacher. With frozen encodings, three 16-coordinate frames gave a linear predictor higher error than one 48-coordinate frame on the same next-frame target. In a separate 200-update adaptation of the encoder’s final feed-forward block, three-frame training gave no clear advantage over one-frame training when reading joint angles from a single image. [Capacity comparison](research/reacher_protocol.md) · [Paired adaptation](research/reacher_adapt_protocol.md)

## Evidence and reproduction

A small reconstruction of the published TwoRoom position probe gave a held-out correlation of 0.99548 (paper 0.996, different sample). The oscillator and paired-motion studies are project experiments. [Paper](https://arxiv.org/abs/2603.19312) · [Reconstruction protocol](baseline/official_protocol.md)

| Entry | Contents |
|---|---|
| [English showcase](LeWorldModel_showcase.ipynb) | Executable analysis and saved figures. |
| [中文研究探索 Notebook](LeWorldModel_lab.ipynb) · [HTML file](LeWorldModel_lab.html) | Research reasoning, physical intuition and counterexamples. |
| [中文实验工作记录](LeWorldModel_experiment_log.ipynb) · [V2.0 HTML](https://github.com/edwardwwwy/lewm-history-representation/releases/download/v2.0.0/experiment-log-zh.html) | Chronological protocols, data sources, seeds and training commands. |

To run locally, restore the V2.0 package with Git and activate a Python 3.13 virtual environment in the project root. The package supplies the pinned checkpoint and model definition. [Recovery package](https://github.com/edwardwwwy/lewm-history-representation/releases/download/v2.0.0/lewm-v2.0-final-recovery.zip) · [Restore instructions](archive/versions.md)

```sh
python -m pip install -r stage1/requirements.txt
python -m jupyterlab LeWorldModel_showcase.ipynb
```

All three notebooks ran in a clean CPU environment. The oscillator training was also repeated from random initialisation. Visual adaptation results were checked from saved weights. [Verification record](research/verification.md) · [Reproduction routes](research/reproduce.md) · [Checkpoint and data provenance](stage1/data/SOURCES.md)

**Attribution.** The LeWorldModel authors supplied the model, pretrained weights and source recordings. The student set the research direction and reviewed each stage. AI assistance contributed to experimental design, code, execution, analysis and writing. [Official implementation](https://github.com/lucas-maes/le-wm)
