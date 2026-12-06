# What does a world model remember about motion?

An undergraduate research project in representation learning, viewed through time and dynamics. LeWorldModel encodes one camera frame at a time. Its predictor sees the recent encodings and motor commands. When two recordings show the same arm pose but different shoulder velocities, their current images can be identical. Which observation would let a predictor tell those futures apart? Which part of the difference survives when the model predicts the next second for itself?

**Read the [English research notebook](LeWorldModel_showcase.ipynb)** or open its [standalone HTML edition](https://github.com/edwardwwwy/lewm-history-representation/releases/download/v2.0.0/research-showcase-en.html). All figures and outputs are saved.

![Camera frames from two Reacher motions at four times. The current images are identical while the earlier images differ](figures/paired-motion.png)

*One of 64 matched pairs. The two simulated motions pass through the same camera image with different shoulder velocities. The earlier images can distinguish the branches even when the present image and motor commands agree.*

## How the question changed

- **From a frame to a state.** A small reconstruction of the paper’s TwoRoom linear position probe gave a held-out correlation of 0.99548 (paper 0.996, different sample). In a separate Reacher test, removing visual history raised average latent prediction error. The change in wrist-angle error was inconclusive. Repeating the present frame can also create unfamiliar inputs. [Paper](https://arxiv.org/abs/2603.19312) · [Reconstruction protocol](baseline/official_protocol.md)
- **What gets learned when the encoder has room for one number?** For a noisy oscillator, a second position measurement partly resolves the direction of travel. At a 60° rotation, it changes which of two candidate codes, position or energy, has the smaller next-code error. A small pixel encoder trained without these physical labels changed from an energy-dominated to a phase-dominated readout in two of four initialisations. One seed learned a threefold angular pattern. The candidate calculation explains why the choice is available. The neural experiment shows why the learned choice needs checking. [Pixel experiment](capacity/pixel_protocol.md) · [Post-hoc angular check](capacity/pixel_symmetry_protocol.md)
- **What carries back to vision?** Giving a linear predictor three compressed 16-coordinate frames still gave higher error than one 48-coordinate frame on the same full 192-coordinate target (0.834 versus 0.566). In a separate matched, 200-update adaptation of the visual backbone’s final block, the extra single-frame joint-angle readout advantage of three-frame training was small and uncertain (−0.037°, trajectory-bootstrap interval −0.077° to +0.001°). This motivated holding the present and actions fixed and asking what the past alone could distinguish. [Fixed-input budget](research/reacher_protocol.md) · [Backbone adaptation](research/reacher_adapt_protocol.md)

![Five prediction horizons showing the agreement between real joint-angle and visual-code directions over time, and the accuracy of the predicted branch difference](figures/latent-evolution.png)

*Across 64 pairs from 32 source trajectories, the joint-angle difference at one second still pointed in nearly the same direction as at 0.2 s (pooled cosine 0.998). The visual-code difference turned (0.111). The open-loop model still captured much of the branch separation at one second. Its squared error on the difference was 90.7% below the error from predicting zero separation. Ordinary error on the two individual paths grew. Recovering a distinction between futures and placing both futures correctly are different demands.* [Five-step protocol and follow-up camera control](research/reacher_rollout_protocol.md)

These findings concern one frozen Reacher checkpoint, one camera and a local motion intervention. Changing the pose also changes which pixels respond to a joint offset. The results leave open how much of the turning comes from rendering and how much from the encoder. The oscillator supplies a setting in which representation *formation* can be studied directly. Evidence for that mechanism in the visual backbone is more limited.

## Read or reproduce

| Entry | What it contains |
|---|---|
| [English showcase](LeWorldModel_showcase.ipynb) | Five questions, six executable cells and three figures. |
| [中文研究探索 Notebook](LeWorldModel_lab.ipynb) · [离线阅读](https://github.com/edwardwwwy/lewm-history-representation/releases/download/v2.0.0/research-narrative-zh.html) | 第一人称研究主线。从照片中缺失的运动信息出发，经过振子的表征选择，回到机械臂的两条未来。 |
| [中文实验工作记录](LeWorldModel_experiment_log.ipynb) · [离线阅读](https://github.com/edwardwwwy/lewm-history-representation/releases/download/v2.0.0/experiment-log-zh.html) | 十一节按实际顺序保留模型调用、梯度检查、训练、反例、参数、命令与数据来源。 |
| [Reproduction routes](research/reproduce.md) · [Recovery instructions](archive/versions.md) | Read archived results, recompute from saved inputs, or retrain selected models. |

To run locally, use Python 3.13 and Git. Restore the [V2.0 recovery package](https://github.com/edwardwwwy/lewm-history-representation/releases/download/v2.0.0/lewm-v2.0-final-recovery.zip) or clone the tag. The package includes the pinned Reacher checkpoint and model definition. In the project root, create a virtual environment with `python -m venv .venv`, activate it, then start Jupyter with the following commands.

```sh
python -m pip install -r stage1/requirements.txt
python -m jupyterlab LeWorldModel_showcase.ipynb
```

Select the environment’s Python kernel. The notebooks use bundled trajectories, encodings and fitted models. For independent regeneration, see the [official checkpoint and input provenance](stage1/data/SOURCES.md), [raw-image and simulator routes](research/data/README.md) and [verification record](research/verification.md).

**Research provenance.** The student set the research direction and reviewed the work at successive stages. AI assistance contributed to experimental design, implementation, execution, checks and writing. The notebooks expose the calculations, evidence and limits that a reader can inspect independently. LeWorldModel, its published benchmarks, the pretrained weights and the source recordings are the work of the [original authors](https://github.com/lucas-maes/le-wm).
