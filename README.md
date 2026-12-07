# Temporal Representations in World Models

**An exploration of representation learning through time and dynamics, using LeWorldModel (JEPA).**

[**English research notebook**](Notebook/EN_Showcase.ipynb) · [Official release 1.0](https://github.com/edwardwwwy/JEPA-Temporal-Representations/releases/tag/v1.0.0)

## Motivation

In physics, a moving object's state includes both position and velocity. A single image of a robot arm reveals its pose but may not reveal its velocity. A sequence of images provides additional information about its motion.

LeWorldModel (LeWM) encodes each image separately and predicts the next embedding from recent observations and motor commands. This inspired an exploration of how history influences the features learned by an encoder and how information about motion propagates through latent predictions.

## Research process

- **Understanding LeWorldModel.** Ran the official Reacher checkpoint, checked a training update and reconstructed the published TwoRoom position-readout experiment on a smaller sample. Tested the predictor with and without real visual history.
- **Studying representation learning in controlled systems.** Compared candidate physical representations of noisy oscillators, then trained small predictive models from images while varying history length, latent dimension, dynamics and prediction objectives.
- **Returning to the world model.** Compared history and representation dimension in the pretrained model, including short encoder adaptations. Constructed matched robot-arm motions and followed their physical and latent trajectories across multiple prediction steps.

## Selected results

Real visual history reduced the mean next-embedding prediction error on Reacher, but the advantage did not clearly carry over to wrist-angle prediction. This motivated a closer look at what history changes in the learned representation.

### Temporal context and learned features

![Learned oscillator encodings under one-frame and two-frame training conditions.](figures/oscillator-representations.png)

*Each panel shows a scalar encoder's response across an oscillator's position (horizontal axis) and velocity (vertical axis). The predictor receives one frame during training in the top row and two in the bottom row; columns are matched initialisations.*

In a controlled oscillator that rotates by 60° each step, energy is easier to predict from one observation than position. A second position tells us something about the motion phase, and reverses this ranking for a linear predictor. Energy gains essentially nothing from history in this example. In pixel-based self-supervised training, two of four matched initialisations show a corresponding shift from energy-like encodings (rings) to signed phase projections (bands). Other initialisations learn different features, including an unexpected threefold angular pattern.

In Reacher, three PCA-compressed 16-dimensional frames did not match one 48-dimensional frame on a common prediction target. Short encoder adaptation also showed no clear single-frame joint-angle readout advantage from longer training history.

### Motion history and latent dynamics

![Two different Reacher motions meeting at the same pose.](figures/paired-motion.png)

*Two simulated motions have identical camera images at 0 s and receive identical motor commands, but arrive with different velocities. The first two columns show the differing visual histories; the final column shows their actual next observations.*

![Physical fingertip paths and projected latent-space paths.](figures/physical-latent-paths.png)

*Left: physical fingertip trajectories for one pair. Right: a two-dimensional projection of their 192-dimensional image embeddings. Solid lines represent encoded simulator observations; dashed lines represent the model's predictions without new images.*

Across 64 paired motions, LeWorldModel retained much of the distinction between the two trajectories after five prediction steps (one second). The pooled squared error in their latent difference was 90.7% lower than the baseline of predicting identical futures, although 14 pairs did not beat that baseline. At the same time, the overall prediction error increased.

Across the paired motions, the joint-angle difference remained nearly aligned with its direction at the first future step, whereas the latent difference changed direction as the arm moved. This suggests a distinction between preserving information about past motion and accurately predicting the entire future trajectory. The changing latent direction also reflects changes in the visual observation itself, not necessarily the encoder alone.

## Related work

- **[LeWorldModel](https://arxiv.org/abs/2603.19312)** (Maes et al., 2026) — the model studied here. Its end-to-end learning objective combines next-embedding prediction with regularisation of the representation distribution. [Official implementation](https://github.com/lucas-maes/le-wm).
- **[I-JEPA](https://arxiv.org/abs/2301.08243)** (Assran et al., 2023) — an earlier approach to self-supervised learning based on predicting image features rather than reconstructing pixels.
- **[V-JEPA 2](https://arxiv.org/abs/2506.09985)** (Assran et al., 2025) — scales video-based feature prediction and learns an action-conditioned latent world model for robot planning.
- **[Learning Latent Dynamics for Planning from Pixels (PlaNet)](https://proceedings.mlr.press/v97/hafner19a.html)** (Hafner et al., 2019) — a recurrent latent state-space model for learning dynamics and planning from images under partial observability.
- **[Predictive Representations of State](https://proceedings.neurips.cc/paper_files/paper/2001/hash/1e4d36177d71bbb3558e43af9577d70e-Abstract.html)** (Littman, Sutton and Singh, 2001) — a conceptual connection to describing the state of a controlled system through predictions of its future observations.

## Discussion and future directions

The experiments suggest that the usefulness of history depends on both the dynamics of the system and the features selected by the training objective. They do not establish a universal relationship between history and representation capacity, or demonstrate a planning advantage.

- **Temporal context and state estimation:** compare frame histories with learned memory or recurrent state representations under partial observability.
- **Representation learning and capacity:** train visual encoders at different widths, rather than only compressing pretrained representations, and examine which motion-related information is retained.
- **Geometry of latent dynamics:** study how representations of the same physical perturbation change across poses, viewpoints and longer prediction horizons.
- **Predictive information and control:** investigate whether preserving distinctions between similar motions helps a world model choose between actions in situations where those distinctions matter.

## Project materials

[Reproduction](research/reproduce.md) · [Download the 1.0 recovery package](https://github.com/edwardwwwy/JEPA-Temporal-Representations/releases/download/v1.0.0/lewm-1.0-recovery.zip)

Student-directed undergraduate research and learning project. Experimental design, implementation, analysis and writing used AI assistance. The original architecture, pretrained weights and source recordings are from the LeWorldModel authors.
