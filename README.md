# Visual History and Representation Dynamics in LeWorldModel

*An undergraduate research exploration of representation learning through time and dynamics.*

A photograph can tell us where a robot arm is, but not necessarily which way it is moving. Two arms can pass through exactly the same pose, execute identical motor commands, and still have different futures.

This project starts from that observation. If a world model can use past observations, how does that affect what its encoder learns to represent? And when a model predicts several steps into the future without seeing new images, what becomes of the information carried by its history?

I explore these questions using **LeWorldModel (LeWM)**, a joint-embedding predictive architecture (JEPA), and controlled dynamical systems.

[**English research notebook**](LeWorldModel_showcase.ipynb) · [Chinese research notebook](LeWorldModel_lab.ipynb) · [Experiment log](LeWorldModel_experiment_log.ipynb)

## Two motions that share a pose

![Two Reacher motions arriving at the same pose with different velocities.](figures/paired-motion.png)

The third column shows two pixel-identical images. The simulated arms have different angular velocities, but receive the same motor commands before and after they meet. A predictor receiving only the current image and actions cannot distinguish their futures. Earlier observations give it a chance to do so.

Using the frozen official model, I follow 64 such pairs over five prediction steps (one second), beginning with three real observations and then feeding the model its own predicted embeddings.

![Left: evolution of the joint-angle and observed latent differences. Right: prediction of the difference over five steps.](figures/latent-evolution.png)

- **Left:** The joint-angle difference stays almost aligned with its initial direction (cosine 0.998), while the corresponding visual embedding difference changes direction (0.111). A separate rendering experiment shows that the same joint offset affects different pixels at different poses.
- **Right:** At one second, the free-running predictor reduces the squared error of the latent difference by 90.7%, relative to predicting identical futures. This is a pooled difference score, not a measure of overall prediction accuracy; 14 of the 64 pairs do not beat the baseline.

The most interesting observation is that the model can follow how two motions diverge even as its predictions of their common trajectory drift. This is one way to look at the temporal evolution of learned representations, rather than simply comparing aggregate prediction errors.

## How the question developed

| Stage | Question and observation |
| --- | --- |
| **1. Understand the published model** | Reproduce official inference, verify a training update, and reconstruct the TwoRoom position probe on a separate local project split (correlation 0.99548, paper 0.996; different sample). Removing past images worsens average next-embedding prediction, without a clear wrist-angle benefit. |
| **2. Explore feature selection through dynamics** | In a controlled oscillator, history reverses the preference between position and energy for linear self-prediction. Two of four paired scalar encoders trained on pixels show a related change from energy-like to signed phase representations. Other initialisations learn different features, including an unexpected third angular harmonic. |
| **3. Connect time and capacity** | Two independent oscillators illustrate how observability depends on dynamics. A feature that helps predict the physical state need not be easy to predict in its own latent space. In the official visual model, three 16-dimensional frames do not match a single 48-dimensional frame on a common target, and short encoder adaptation gives no clear single-frame angle-readout advantage from longer history. |
| **4. Follow latent dynamics** | Construct matched robot motions with the same current image and actions, then isolate the evolution of their difference from the error in their common motion. This is the paired-motion experiment shown above. |

## What this project establishes — and what it does not

The controlled experiments show that the amount of history available during training can influence which features a network learns. The frozen-model experiments show that earlier motion can continue to affect predicted embeddings after real observations are no longer supplied. They do **not** establish that history always compensates for reduced latent capacity, that the official model explicitly represents velocity, or that the interventions improve planning or control.

The project is an exploration of predictive representations, not a new model architecture or performance benchmark. The [English notebook](LeWorldModel_showcase.ipynb) presents representative experiments, while the [Chinese research notebook](LeWorldModel_lab.ipynb) develops the reasoning and counterexamples in more depth.

## Notebooks and reproducibility

| File | Purpose |
| --- | --- |
| [English research notebook](LeWorldModel_showcase.ipynb) | A concise, executable presentation of the research question and representative results. |
| [中文研究探索](LeWorldModel_lab.ipynb) | The full research narrative, physical intuition and key experiments. |
| [中文实验工作记录](LeWorldModel_experiment_log.ipynb) | Chronological methods, derivations, controls, training settings, results and rerun commands. |

The notebooks include saved outputs. All three were verified in a clean CPU environment for the V2.0 release; the controlled oscillator training was also repeated from random initialisation. Visual adaptation was evaluated from saved weights. Full pretraining of the published LeWM model was not repeated.

- [V2.0 release and recovery package](https://github.com/edwardwwwy/lewm-history-representation/releases/tag/v2.0.0)
- [Reproduction instructions](research/reproduce.md) · [Verification](research/verification.md) · [Data and checkpoint provenance](stage1/data/SOURCES.md)

## References and attribution

- [LeWorldModel paper](https://arxiv.org/abs/2603.19312) and [official implementation](https://github.com/lucas-maes/le-wm): original architecture, pretrained weights and source recordings.
- [Oscillator study](capacity/README.md), [paired motion](research/reacher_motion_protocol.md) and [latent rollout](research/reacher_rollout_protocol.md): experimental methods developed for this project.

The student directed the research questions and reviewed the stages of the project. AI assistance contributed to experimental design, code, execution, analysis and drafting.
