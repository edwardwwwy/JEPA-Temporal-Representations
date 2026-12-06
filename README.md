# Temporal Representations in World Models

**LeWorldModel / JEPA · Representation Learning · Temporal Dynamics**

An exploration of representation learning from the perspective of time and dynamics. This project uses LeWorldModel and simulated physical systems to study visual history, learned state representations and the evolution of representations during prediction.

[**English Notebook**](LeWorldModel_showcase.ipynb) · [中文研究探索](LeWorldModel_lab.ipynb)

## Research

- **World models:** LeWorldModel inference, training verification and analysis of temporal context.
- **Representation learning:** controlled dynamical systems, feature selection, observability and the relationship between temporal information and representation capacity.
- **Latent dynamics:** prediction in learned representation spaces, multi-step rollouts and the relationship between physical motion and latent-space trajectories.

## Selected visualisations

### Motion and latent dynamics

![Paired Reacher trajectories with an identical current image.](figures/paired-motion.png)

Two robot-arm trajectories pass through the same pose with different velocities. Their current images and motor commands are identical, while their earlier visual histories and subsequent motion differ.

![Evolution of physical and latent differences during prediction.](figures/latent-evolution.png)

The joint-angle difference stays nearly aligned with its initial direction, while the corresponding latent-space difference changes direction. In a 64-pair experiment, the frozen LeWorldModel preserves much of this distinction over five prediction steps (one second) without new images, even as the overall prediction error grows.

### Learned representations of a dynamical system

![Scalar encoders trained with different amounts of history.](capacity/results/pixel_response_maps.png)

Learned representations of an oscillator under different training histories and initialisations, including energy-like, phase-like and threefold angular patterns.

## Project materials

- [Experiment log (中文)](LeWorldModel_experiment_log.ipynb)
- [Reproduction and archived results](research/reproduce.md)
- [V2.0 release](https://github.com/edwardwwwy/lewm-history-representation/releases/tag/v2.0.0)

Based on [LeWorldModel](https://arxiv.org/abs/2603.19312) and its [official implementation](https://github.com/lucas-maes/le-wm). Student-directed undergraduate research with AI-assisted design, implementation, analysis and writing.
