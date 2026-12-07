# What was rerun for V2.0

The application material was checked on a new Windows 11 virtual environment using CPython 3.13.5, NumPy 2.4.6 and PyTorch 2.12.0+cpu. The environment was installed from [the project requirements](../stage1/requirements.txt) and passed `python -m pip check`. A clean source tree supplied the tracked experiments. The two external model files came from the checksummed recovery archive. Hugging Face networking was disabled for the notebook runs.

| Check | Inputs and calculation | Result |
|---|---|---|
| Execute the documents | Clear every code output, select a kernel bound to the fresh environment, run top to bottom in the repository root | Chinese exploration 13 code cells / 8 figures, Chinese log 35 / 18, English showcase 6 / 3. |
| Published-task reconstruction | Refit the TwoRoom linear position readout. Separately recompute the two Pearson correlations from the saved predictions. | Axis mean 0.995476 on the project's split. The original paper reports 0.996. [Inputs and sample definition](../baseline/official_protocol.md) |
| Frozen-model and physical readouts | Re-evaluate the real/repeated histories. Compare the aggregated errors to the window table and the physical probe to its held-out trajectories. | Latent MSE 0.006454 / 0.009127. Repetition wins on 315 of 1,216 windows. Mean wrist errors 3.109° / 3.158°, with zero inside the paired interval. [History protocol](../history/protocol.md) · [Wrist protocol](../dynamics/protocol.md) |
| Training from random initialisation | Retrain all 16 original pixel-oscillator conditions on CPU, with the four recorded seeds, two widths and two predictor histories, then refit the held-out probes. | Training image hash and each batch-sequence hash match. The eight paired comparisons all retain their archived flip classifications. Maximum absolute discrepancy across their phase, energy and contrast differences was 1.03 × 10⁻⁸. [Training protocol](../capacity/pixel_protocol.md) |
| Visual adaptation | Re-evaluate the saved final-block weights and inspect trajectory-paired readouts. | H3 minus H1 mean joint-angle MAE −0.036964°, interval [−0.077099°, +0.000945°]. [Protocol](reacher_adapt_protocol.md) |
| Five-step dynamics | Feed the recorded paired initial encodings and action windows through the official frozen predictor. Recompute the separation score over all 192 coordinates. | One-second score 0.906597 open loop and 0.933449 with observations. At that horizon 14/64 open-loop pairs individually did no better than predicting zero difference. [Trajectory definition](reacher_rollout_protocol.md) |

To repeat the from-scratch training check from the root, run the commands below. They write to a fresh directory and leave the archived results available for comparison.

```sh
python -m capacity.pixel_jepa --device cpu --output local_inputs/oscillator-check
python -m capacity.pixel_evaluation --models local_inputs/oscillator-check/pixel_models.npz --output local_inputs/oscillator-check
```

The V2.0 documentation check resolved 478 local links across 35 files. A browser loaded all three offline pages at 390 and 1,080 pixels, decoded each embedded figure and found no horizontal page overflow.

To regenerate the current offline pages, install the [project requirements](../stage1/requirements.txt) and run the command below from the repository root. It writes an HTML file beside each Notebook using its saved outputs. Formulas render locally as MathML, and the figures are embedded in the HTML. If you have changed any code cells, run them in order and save the Notebook before exporting.

```sh
python stage1/export_notebook.py Notebook/CN_Exploration.ipynb Notebook/CN_Log.ipynb Notebook/EN_Showcase.ipynb
```

The release check uses the pretrained LeWorldModel for inference and a one-update gradient check. Visual adaptation scores use archived weights. Repeating upstream pretraining, refitting every visual model and rerendering every simulator image are outside this verification run. Instructions for the original image data and optional simulator dependencies are in the [data record](data/README.md).
