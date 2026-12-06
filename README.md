# Temporal Representations in World Models

**Representation learning through time and dynamics**

This undergraduate research project explores how neural networks represent physical motion and how temporal information influences learned representations. It combines experiments on LeWorldModel (JEPA) with simulated dynamical systems.

LeWorldModel encodes each camera image into a vector and predicts future vectors from recent observations and actions. The project studies both what the encoder learns during training and how these representations evolve during prediction.

[**English research notebook**](LeWorldModel_showcase.ipynb) · [中文研究笔记](LeWorldModel_lab.ipynb)

## Project work

- Ran the official LeWorldModel checkpoint, checked a training update and reconstructed the published TwoRoom position-readout experiment on a smaller sample.
- Trained small predictive representation models on simulated oscillators to study the effects of history, representation capacity and physical dynamics on learned features.
- Analysed the pretrained model in Reacher, including history ablations and multi-step prediction in latent space.

## Motion in physical and latent space

![Two Reacher motions that reach the same pose with different velocities.](figures/paired-motion.png)

The two rows show different movements of a robot arm under identical motor commands. At 0 s, the camera images are identical, but the velocities differ. Their earlier images are the only information available to the model that distinguishes the two motions.

![Measured physical paths and a two-dimensional projection of observed and predicted latent paths.](figures/physical-latent-paths.png)

**Left:** paths of the two robot-arm fingertips in physical space. **Right:** the same two motions represented in the model's latent space (shown in a two-dimensional projection). Solid lines are the encoded simulator observations; dashed lines are the predictions produced without new images. Across 64 paired motions, the pretrained model retained much of the distinction between the two movements over five prediction steps, despite increasing overall prediction error.

## Learned representations of a physical system

![Learned scalar encodings across the oscillator phase plane.](figures/oscillator-representations.png)

Each panel visualises the output of a one-dimensional encoder across an oscillator's position and velocity. The predictor receives one frame during training in the top row (H=1), and two in the bottom row (H=2). Some encoders shift from representing energy (rings) to a signed combination of position and velocity (bands). Other initialisations produce different patterns.

---

[Experiment log (中文)](LeWorldModel_experiment_log.ipynb) · [Reproduction](research/reproduce.md) · [V2.0 release](https://github.com/edwardwwwy/lewm-history-representation/releases/tag/v2.0.0)

Based on [LeWorldModel](https://arxiv.org/abs/2603.19312) ([official implementation](https://github.com/lucas-maes/le-wm)). Student-directed research with AI-assisted design, implementation, analysis and writing.
