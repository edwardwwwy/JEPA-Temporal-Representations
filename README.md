# Observation History and Latent Dynamics in World Models

**Exploring the influence of temporal context on learned features and motion in latent space.**

This project investigates how the history available to a world model affects the representation it learns. It trains predictive encoders on simulated oscillators with different history lengths and analyses how the official [LeWorldModel](https://arxiv.org/abs/2603.19312) predicts different robot-arm motions through its latent space.

[English research notebook](Notebook/EN_Showcase.ipynb)

## Motivation

A world model needs a representation of the world that is useful for predicting what happens next. In LeWorldModel, each camera image is encoded separately, while a predictor combines recent encodings with motor commands to predict the next encoding. The encoder and predictor learn together.

This design suggests a connection to physics. Consider two ways of describing an oscillator: its position and its energy. A single position measurement does not tell us the direction of motion, but a sequence of positions provides more information. Energy evolves differently and, in the oscillator considered here, is already relatively predictable from one measurement.

If an encoder has limited capacity, the amount of history available to the predictor might influence which of these features the encoder learns to retain. This is the starting hypothesis of the project.

## Learning representations of a physical system

After reproducing part of LeWorldModel, I ran a simple history ablation. Changing the inputs to a frozen predictor affects its predictions but leaves the encoder unchanged. To study how history influences learning, I turned to a simulated oscillator whose physical state is known.

Each training image contains a point in the oscillator's phase plane: its horizontal and vertical coordinates encode position and velocity. The image encoder must compress both into a single number. Within each matched pair, the networks share their initial weights and data but differ in whether the predictor receives one frame or two. Neither network receives physical-state labels.

To see what the trained encoder has learned, I evaluate its output at different points in the phase plane. The colour of each point below represents the encoder's output, not its prediction error. A ring-like pattern corresponds to an energy-like representation; parallel bands correspond to a signed combination of position and velocity.

![Scalar encodings across the oscillator phase plane under different training histories.](figures/oscillator-representations.png)

*Top: one-frame prediction history. Bottom: two-frame history. Each column is a matched pair of training runs.*

In two of the four matched pairs, increasing the history changes the learned representation from energy-like rings to signed phase projections. The other pairs learn different patterns, including a threefold angular structure. That unexpected feature is also related to the dynamics: a rotation of 60° changes the sign of the third angular harmonic.

The experiment illustrates how the temporal structure of the task can influence learned features, although the effect varies across initialisations.

### Time and representation capacity

This leads to a capacity question: can two independent oscillators share one encoding coordinate if the predictor can look back in time? Classical observability explains why different motion frequencies can make their contributions to a mixed measurement distinguishable. But the training objective matters. In the double-oscillator experiments, encoding a mixture of both positions helps predict their physical states while making the encoding itself harder to predict. A representation that retains more useful physical information is not necessarily favoured by self-prediction.

## Returning to LeWorldModel

I tested this trade-off in the official Reacher model by comparing three PCA-compressed 16-dimensional image embeddings with one 48-dimensional embedding on the same prediction target. The wider current frame performed better. Short fine-tuning of the visual encoder also showed no clear advantage in single-frame pose readout from longer training history.

One difficulty is that ordinary robot recordings already contain correlations between actions and movement. To examine visual history more directly, I constructed pairs of simulated motions that reach exactly the same pose while retaining different velocities, under identical motor commands.

![Paired Reacher motions with the same current image and different histories.](figures/paired-motion.png)

*At 0 s (third column), the camera images are identical. The earlier images reveal different movements, and the final column shows the actual next observations.*

## Following motion through latent space

Since the current image and actions are identical, any difference between the model's forecasts comes from the earlier images. I follow both motions for five prediction steps to see whether this distinction survives as the model predicts without new observations.

![Physical fingertip trajectories and latent-space trajectories.](figures/physical-latent-paths.png)

*Left: fingertip paths in physical space. Right: observed embeddings (solid lines) and predicted embeddings (dashed lines), shown in a common two-dimensional projection for this pair. Quantitative evaluation uses the full 192-dimensional space.*

Looking at the two trajectories together reveals something that an overall prediction error can obscure. If both forecasts drift in the same direction, the model may still predict the difference between them accurately even though the predicted latent trajectories are individually inaccurate.

Across 64 matched pairs, the model still predicts much of the latent difference after one second, even as the common trajectory accumulates error. Fourteen pairs do not beat the reference of predicting identical futures. One further observation is that a nearly constant direction of physical joint-angle offset maps to changing directions in latent space as the robot moves. Static rendering controls show that this also reflects changes in the visual input.

## Discussion

The controlled experiments show how history can affect feature selection; the Reacher analysis explores how motion differences persist through an existing learned model. Whether the first mechanism also explains the second remains open. A next step would vary encoder capacity and training history jointly, then apply the paired-motion analysis to determine which aspects of motion prediction are affected. The same approach could investigate recurrent state representations or the usefulness of these differences for action selection.

## Related work

- [LeWorldModel](https://arxiv.org/abs/2603.19312) (Maes et al., 2026) — the model studied in this project, including its learned latent dynamics and physical-state probes. [Official implementation](https://github.com/lucas-maes/le-wm).
- [I-JEPA](https://arxiv.org/abs/2301.08243) (Assran et al., 2023) and [V-JEPA 2](https://arxiv.org/abs/2506.09985) (Assran et al., 2025) — related approaches to predictive visual representations.
- [PlaNet](https://proceedings.mlr.press/v97/hafner19a.html) (Hafner et al., 2019) — learning latent dynamics from pixels under partial observability.
- [Predictive Representations of State](https://proceedings.neurips.cc/paper_files/paper/2001/hash/1e4d36177d71bbb3558e43af9577d70e-Abstract.html) (Littman, Sutton and Singh, 2001) — the relationship between representations of state and future observations.

---

[English research notebook](Notebook/EN_Showcase.ipynb) · [Reproduction guide](research/reproduce.md) · [Download the 1.0 recovery package](https://github.com/edwardwwwy/JEPA-Temporal-Representations/releases/download/v1.0.0/lewm-1.0-recovery.zip)

Undergraduate research and learning project with AI-assisted experimental design, implementation, analysis and writing. Detailed methods and reproducibility records are in the experiment log. Official model weights and recordings are credited to the LeWorldModel authors.
