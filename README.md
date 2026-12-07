# Temporal Representations in World Models

**An exploration of representation learning through time and dynamics using LeWorldModel (JEPA).**

[English research notebook](Notebook/EN_Showcase.ipynb) · [Official release 1.0](https://github.com/edwardwwwy/JEPA-Temporal-Representations/releases/tag/v1.0.0)

## Motivation

LeWorldModel learns an image representation and an action-conditioned predictor jointly. The predictor uses a history of frame embeddings to forecast a future embedding, rather than reconstructing future images. This temporal prediction mechanism is already part of the published model.

The focus of this project is the implication of that mechanism for representation learning. The same physical system can be described by features with very different dynamics: position, velocity, phase or energy, for example. A feature that is hard to predict from one observation may become useful when the predictor can access earlier observations. With a limited representation capacity, changing the prediction history could therefore change **which features the encoder learns**, not just how accurately the predictor uses them.

The project investigates this idea using controlled physical systems, then examines how histories and their associated motion differences are represented in a pretrained visual world model.

## Research process

1. **Understand the published model.** Run the official Reacher checkpoint and verify the gradient path. Reconstruct the TwoRoom position-readout experiment on a small local split (mean Pearson correlation 0.99548, against 0.996 in the paper). Establish a frozen-model history-ablation baseline. This is a partial reproduction, not a full pretraining replication.
2. **Study how a representation forms.** Use noisy oscillators to compare the predictability of candidate features, then train small JEPA-style models from pixels under matched conditions. Vary temporal context, representation width, dynamics and prediction objectives. Evaluate the learned features using physical readouts rather than relying solely on the prediction loss.
3. **Return to LeWorldModel.** Examine whether history compensates for a narrower visual representation, using both post-training compression and limited encoder adaptation. Since these tests show no clear compensation and actions already predict much of the observed motion, construct matched robot-arm motions to isolate differences attributable to visual history and follow them over time.

## Representation learning in controlled dynamical systems

![Scalar encodings across the oscillator phase plane under different training histories.](figures/oscillator-representations.png)

*Horizontal and vertical axes are position and velocity; colours show the standardised output of a trained scalar encoder. The predictor receives one frame in the upper row and two in the lower row. Models in each column start from the same initialisation.*

For a noisy oscillator rotating by 60° per step, energy is easier to predict than position from a single observation. A second position observation provides information about motion phase, reversing the ranking for a linear predictor. In pixel-based training, two of four matched one-dimensional models show a corresponding change from energy-like encodings (rings) to signed phase projections (bands). Other initialisations behave differently, including an unexpected threefold angular pattern.

Extending the system to two oscillators reveals a further distinction. Classical observability explains why a history of mixed position measurements can distinguish different frequencies. But a representation that allows reconstruction of the physical state need not be the easiest representation to predict in its own latent space. In the different-frequency example, encoding the sum of two positions improves physical-state prediction while worsening self-prediction, compared with encoding one position alone.

This motivates an important evaluation choice: compare models on a common future target before interpreting lower prediction loss as better use of history. A model might instead have learned a different, more predictable target.

## Experiments in LeWorldModel

### Temporal context and visual representation capacity

Using the official frozen Reacher encoder, three 16-dimensional PCA-compressed frames did not match a single 48-dimensional frame when predicting the same full-width future embedding. A short adaptation of the visual encoder also showed no clear single-frame joint-angle readout advantage from a longer training history.

These results do not confirm that the learned feature-selection effect in the oscillator transfers to the official visual model. They also show why a more controlled analysis is useful: in ordinary recorded motion, motor commands alone are already highly informative about future angular velocity.

### Latent dynamics of paired motions

![Paired Reacher motions with the same current image and different histories.](figures/paired-motion.png)

*Two simulated robot arms receive identical motor commands throughout. They reach the same pose at 0 s with different velocities. The first two columns show the past observations; the last shows the actual next image.*

The next experiment isolates the effect of earlier motion in the existing, full-width predictor. Rather than measuring only the overall prediction error, the analysis separates errors in the two motions' common midpoint from errors in the difference between their embeddings.

![Physical fingertip trajectories and latent-space trajectories.](figures/physical-latent-paths.png)

*One representative pair: actual fingertip paths (left); encoded observations and model forecasts in a local two-dimensional latent projection (right). Solid lines show encoded observations and dashed lines show forecasts without new images. The projection is derived from the observed trajectory for display; quantitative evaluation uses all 192 dimensions.*

Across 64 paired motions, the frozen model's five-step forecasts reduced the pooled squared error of the latent difference by 90.7% relative to predicting identical futures, although 14 pairs did not beat this reference. Meanwhile, the ordinary per-trajectory prediction MSE increased from 0.00682 to 0.01801, mostly due to drift in the common midpoint.

The same physical offset can also map to different latent directions as the robot changes pose. A static rendering control shows that this change is already visible in pixel differences, so it cannot be attributed solely to the learned encoder.

Using LeWorldModel’s existing rollout mechanism, the paired analysis reveals that accuracy about the difference between two nearby motions and accuracy about their common trajectory can evolve differently.

## Discussion and future work

The controlled experiments suggest that temporal context, dynamics and the training objective can govern feature selection. The Reacher experiments examine a separate aspect of the problem: how motion differences propagate through an already learned latent model. A convincing link between these two investigations remains open.

A natural extension would be to vary encoder capacity and training history jointly, then evaluate the same paired motions using separate errors for the common trajectory and the motion difference. Other directions include examining these differences across viewpoints, comparing explicit frame histories with recurrent state representations, and testing whether the distinctions retained in latent predictions matter for action selection.

The present work is an undergraduate exploration of predictive representations and latent dynamics, not a new architecture or a claim of improved planning performance.

## Related work

- **[LeWorldModel](https://arxiv.org/abs/2603.19312)** (Maes et al., 2026) — the primary model studied here. It already includes latent prediction with temporal context, physical-state probes, embedding-width ablations and analyses of latent trajectories. This project uses its [official implementation](https://github.com/lucas-maes/le-wm).
- **[I-JEPA](https://arxiv.org/abs/2301.08243)** (Assran et al., 2023) and **[V-JEPA 2](https://arxiv.org/abs/2506.09985)** (Assran et al., 2025) — related approaches to learning representations through image or video feature prediction; V-JEPA 2 also investigates action-conditioned prediction for robot planning.
- **[Learning Latent Dynamics for Planning from Pixels (PlaNet)](https://proceedings.mlr.press/v97/hafner19a.html)** (Hafner et al., 2019) — latent state-space models for dynamics and planning under partial observability.
- **[Predictive Representations of State](https://proceedings.neurips.cc/paper_files/paper/2001/hash/1e4d36177d71bbb3558e43af9577d70e-Abstract.html)** (Littman, Sutton and Singh, 2001) — a conceptual connection to representing the state of a controlled system through predictions of future observations.

## Project materials

[English research notebook](Notebook/EN_Showcase.ipynb) · [Reproduction guide](research/reproduce.md) · [Download the 1.0 recovery package](https://github.com/edwardwwwy/JEPA-Temporal-Representations/releases/download/v1.0.0/lewm-1.0-recovery.zip)

The project uses official model weights and recordings. Experimental design, implementation, analysis and writing used AI assistance under student direction and review. The experiment log records the original conditions, code, negative results and rerun commands.
