# Anoxic spreading depolarization simulation based on *Drosophila* connectome data

When a brain loses oxygen, it fails through **spreading depolarization (SD)**: a wave that silences neurons as potassium (K⁺) builds up outside the cells. This project asks whether the *wiring* of a brain changes when that happens.

A whole fruit fly brain was simulated as a network of spiking neurons built from the published connectome, together with extracellular K⁺, energy failure and glia. Oxygen was then cut, and the real wiring was compared with rewired brains in which every neuron kept its number of connections but not its partners. **In the model, the real wiring delayed death by 6.7 s in the female brain and 8.7 s in the male brain.**

![Fraction of neurons blocked over time after oxygen loss, real and rewired brains](figures/report/Fig3.2_real_wiring_delays_death.png)

*Fraction of neurons blocked after oxygen loss (t = 0) in the female (a) and male (b) model brain. "Death" means the time at which half of all neurons are blocked (t50). The green E→I control breaks only the pairing of neurons that excite and inhibit each other; it did not bring death forward. [All figure legends](figures/report/figure_legends.md)*

**Author:** İlke Barış Şenyurt ([ORCID 0009-0001-5999-4500](https://orcid.org/0009-0001-5999-4500))

**Status:** personal research project, last updated December 2026. It is a simulation study. It has not been peer reviewed, and it was done with extensive help from an AI assistant (see [Use of AI tools](#use-of-ai-tools)).

## Main results

All results are from the model, on two connectomes: female FlyWire (release 783) and male FlyEM CNS (v1.0, brain only).

| Question | Result (female / male) |
|---|---|
| Does the real wiring delay death? | Yes, by 6.7 / 8.7 s (3 noise seeds against 5 rewirings) |
| Is this only because real brains fire less? | Partly. 77 / 82% of the delay remained when rewired brains were slowed to the real firing rate, and 50 / 47% when real brains were sped up to the rewired rate |
| Which connections protect most for their number? | Of the sets tested, those between excitatory and inhibitory neurons that connect to each other in both directions. They hold 13–15% of synapses, and keeping only them real preserved 96 / 73% of the delay at matched rates. Which neurons are linked mattered more than the exact pairs |
| How does the wiring act? | Through K⁺ released by spikes, as expected from how the model is built. Without it the delay disappeared (0.10 / 0.12 s) |
| Is inhibition the reason? | Not supported. Halving all GABA synapses kept 87 / 88% of the delay |

At the same level of depolarization, rewired brains fired about 1.7 times faster than real ones (an exploratory result).

## Limitations

- Each connectome comes from **one fly**. The results show what the model does, not that the effect holds across animals.
- Many parameters come from mammals or are stand-ins, because no fly value exists. The size of the delay depends on some of them: it fell to 3.2–6.3 s with a lower depolarization-block level, and to 1.5–2.1 s with synaptic weights at about a third of their value.
- The model was calibrated to fly measurements of SD speed, onset and recovery, so those matches are not a validation. Of three fly comparisons not used for calibration, one agreed weakly and two failed.
- Rewiring keeps the number of connections of each neuron, but not its total input strength.
- The neurons in the excitatory–inhibitory pairs are also highly connected ones, so the effect of the pairs cannot be fully separated from the effect of being highly connected.
- Every neuron receives background drive from the same distribution and every neuron spikes, which is not true of a real fly brain.

## Repository layout

| Folder | Contents |
|---|---|
| `code/` | The frozen model (v11), all experiments and the plotting script |
| `preprocessing/` | Google Colab notebooks that turn the public connectome data into model inputs |
| `results/runs/` | Small result files of the frozen-model runs: summaries, measures, calibrations, verdicts |
| `results/logs/` | Console logs of the experiments |
| `figures/report/` | Figures of the December 2026 project report, with legends (the report itself is not included) |
| `figures/` | Earlier figure set (v1.0, October 2026) |
| `docs/project_log.md` | Project log: model versions, calibrations, hypotheses and results, including failed ones. Its overview was written at the start of the project and is out of date |
| `development/` | Earlier model versions (v2–v10), kept for the record |

<details>
<summary><b>What each script does</b></summary>

| Script | Purpose | Hypotheses |
|---|---|---|
| `death_v11.py`, `fast_sim_v11.py` | The frozen model: neurons, K⁺ cubes, glia, energy, SD | |
| `runner.py` | Runs conditions and writes summaries | |
| `stage15.py` | Final calibration that froze v11 | |
| `stage16.py` | **Main experiment**: real against rewired wiring | H1–H3 |
| `stage17.py` | Reoxygenation, no-lamina and first loop controls | |
| `stage18.py` | Matched firing rates | H4, H5 |
| `stage19.py`, `stage20.py` | Onset sites, K⁺ clearance, other measures of death, input-preserving rewiring, warm-up | H6–H8 |
| `stage21.py` | Glial capacity, receiver-specific rewiring | H9, H11 |
| `stage22.py`, `stage23.py`, `stage25.py` | Glutamate made neutral | H10 |
| `stage24.py` | Receiver splits, loop replication, photoreceptors | H12–H14 |
| `stage26.py`, `stage27.py`, `stage28.py`, `stage30.py` | Loop connections against matched controls | H15–H19, H22–H24 |
| `stage29.py`, `fast_sim_v11_floor.py` | K⁺ diffusion and K⁺ export at the brain surface | H20, H21, H25 |
| `stage31.py`, `stage31_resume.py` | No K⁺ or no energy cost from spikes; synapse locations swapped | H26, H27 |
| `reanalyse_29_31.py` | Completeness check and brain-only first SD for stages 29 and 31 | |
| `stage32.py`, `stage32_female.py` | Transmitter signs of Shiu et al. | H28 |
| `stage33.py` | SD threshold | H29 |
| `stage34.py` | Comparison with fly measurements | |
| `stage35.py` | Depolarization-block level | H30 |
| `stage36.py` | GABA synapses halved | H31 |
| `check_cubes.py`, `check_cubes2.py`, `check_loops.py` | Checks without simulation | |
| `make_figures.py` | Draws the v1.0 figure set from full run outputs | |

</details>

## Data

The connectome data are public but too large to include. Put the files below in `code/`, or change the file names at the top of `death_v11.py`. No API token is needed.

- **Female (FlyWire, release 783):** `neurons.csv`, `connections_princeton.csv`, `coordinates.csv` and `classification.csv` from [Codex](https://codex.flywire.ai). `preprocessing/flywire_synapse_cubes.ipynb` makes `synapse_cubes_10um.npz` from the 9.5 GB synapse table on [Zenodo](https://doi.org/10.5281/zenodo.10676866).
- **Male (FlyEM male CNS, v1.0):** `preprocessing/malecns_to_model_inputs.ipynb` makes all input files from the data at [male-cns.janelia.org](https://male-cns.janelia.org).

## Running

The runs used Python 3.10.5 on a Windows laptop (Intel Core i7-1255U, 16 GB RAM).

```
pip install -r requirements.txt
cd code
python stage16.py
```

Each experiment writes to `runs/<date>_<time>_v11_<name>/`. One whole-brain run took about 0.5–3 h, and five run in parallel by default. Set `STAGE16_WORKERS` to use fewer, or `STAGE16_SCALE=0.1` for a short test; most other stages have matching variables.

`make_figures.py` needs the full run outputs (about 110 MB), which are not in this repository.

## Hypotheses

31 hypotheses (H1–H31) were written into the [project log](docs/project_log.md), with their run design and decision rule, before the runs that tested them. 19 passed, 2 failed (H12, H16), and 3 failed or could not be tested in one sex (H6, H10, H28). The other 7 were reading rules or mechanism checks without a pass threshold.

![All 31 hypotheses by date and outcome](figures/report/S10_Fig_all_hypotheses.png)

Three things to know when reading them:

- This is not a formal preregistration. The dates are those of the author's own log. H1–H19 were first made public in October 2026, in an earlier copy of this repository that was later deleted and replaced by this one, and H20–H31 in December 2026, in both cases after their runs had finished.
- The direction of the main effect was already known from earlier model versions, and a few tests (such as H13 and H22) include a run made before the hypothesis was written.
- Three rules were changed after some results had been seen (for H10; for H20, H21 and H25; and for female H28). Each change is recorded in the log.

## Use of AI tools

This project was carried out with extensive help of Claude (Anthropic), an AI assistant. The author posed the question, obtained the data, decided on which tests to run and takes full responsibility for the content. Claude wrote and debugged all simulation and analysis code, drafted the project-log, helped the author with the model design, controls and analyses, searching for and checking the literature, interpreting the results and drafting and editing the manuscript.

## References

- Dorkenwald et al. (2024) Neuronal wiring diagram of an adult brain. *Nature* 634:124–138. [doi:10.1038/s41586-024-07558-y](https://doi.org/10.1038/s41586-024-07558-y)
- Schlegel et al. (2024) Whole-brain annotation and multi-connectome cell typing of *Drosophila*. *Nature* 634:139–152. [doi:10.1038/s41586-024-07686-5](https://doi.org/10.1038/s41586-024-07686-5)
- Berg et al. (2026) Sexual dimorphism in the complete *Drosophila* male central nervous system connectome. *Cell* 189:5504–5526. [doi:10.1016/j.cell.2026.08.015](https://doi.org/10.1016/j.cell.2026.08.015)
- Shiu et al. (2024) A *Drosophila* computational brain model reveals sensorimotor processing. *Nature* 634:210–219. [doi:10.1038/s41586-024-07763-9](https://doi.org/10.1038/s41586-024-07763-9)

To cite this repository, see [`CITATION.cff`](CITATION.cff).

## Licence

Code: MIT (see [`LICENSE`](LICENSE)). Figures and documents: CC BY 4.0.
