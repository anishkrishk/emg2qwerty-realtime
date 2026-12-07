# The Cost of Real-Time sEMG Typing

UCLA EC ENGR C147A (Fall 2026) final project. **Report:** [`paper/report.pdf`](paper/report.pdf)

How much keystroke-decoding accuracy does a real-time, low-cost sEMG wristband give up? On subject 89335547 of [emg2qwerty](https://github.com/facebookresearch/emg2qwerty), this project compares convolutional, recurrent, hybrid, and Transformer encoders in causal and bidirectional forms. It also measures the cost of reduced latency, fewer electrodes, lower sampling rates, and single-core CPU inference.

The repository builds on the course starter code ([Calvin-Pang/emg2qwerty](https://github.com/Calvin-Pang/emg2qwerty)), a fork of [facebookresearch/emg2qwerty](https://github.com/facebookresearch/emg2qwerty). Original README, with setup and data instructions: [`README_upstream.md`](README_upstream.md). 

## Results (test session)

CER (%), mean ± s.d. over seeds where available. Delay is the median time from key press to when the key could be emitted (causal models only).

| Model | Params | Greedy CER | CER + char LM | Delay (ms) |
|---|---|---|---|---|
| Bidirectional GRU | 4.4M | 15.2 ± 0.6 | **7.7 ± 0.1** | – |
| Bidirectional CNN+GRU hybrid | 5.6M | 15.5 ± 0.4 | 9.1 ± 0.7 | – |
| Bidirectional Transformer | 5.4M | 17.1 | 8.2 | – |
| TDS conv (provided baseline, causal) | 5.3M | 21.7 ± 0.5 | 15.1 ± 0.4 | 106 |
| Causal CNN+GRU hybrid | 4.0M | **20.3 ± 0.4** | 12.5 ± 0.9 | 100 |
| Causal Transformer | 5.4M | 20.8 ± 0.5 | **11.4 ± 0.6** | −13 |
| Forward GRU | 4.5M | 25.4 | 13.6 | 37 |

<p align="center">
  <img src="paper/figures/fig_lm_slope.png" width="44%" alt="Test CER with greedy decoding and with the character language model, one line per model">
  <img src="paper/figures/fig_latency_tradeoff.png" width="54%" alt="CER versus median keystroke delay for the causal models">
</p>

Main findings:
- **Future context:** worth about five CER points with greedy decoding, and about four with the language model.
- **Best causal model:** depends on the decoder. The causal hybrid is best with greedy decoding; the causal Transformer, which emits keys slightly *before* the press, is best with the language model.
- **Sensing:** 8 electrodes per band or 500 Hz sampling cost about one CER point or less.
- **Compute:** every causal model runs in 0.2–0.54 ms per 8 ms frame on one CPU core when each frame is computed once. Naive re-computation misses the real-time budget by 2–11×.

## What this project adds

| File | Contents |
|---|---|
| `emg2qwerty/modules.py` | `GRUEncoder`, `TDSGRUEncoder` (CNN+GRU hybrid), `TransformerSeqEncoder` (optionally causal) |
| `emg2qwerty/lightning.py` | `EncoderCTCModule`: the shared front end and CTC head with a swappable encoder |
| `emg2qwerty/transforms.py` | `ElectrodeSubset` (electrode ablation) and `Downsample` (anti-aliased resampling) |
| `config/model/{gru,tds_gru,transformer}_ctc.yaml` | Model configs for the new encoders |
| `config/transforms/log_spectrogram.yaml` | Adds the downsampling and electrode-subset steps (no-ops by default) |
| `scripts/evaluate.py` | Whole-session windowed evaluation, greedy and beam + LM decoding, error breakdown, keystroke delay |
| `scripts/benchmark_cpu.py` | Single-core FLOPs, amortized and naive-streaming latency |
| `scripts/make_figures.py` | Paper figures (latency, sensing) and LaTeX tables from the results CSVs |
| `scripts/fig_lm_slope.py` | Greedy vs. language-model CER chart, from `results_test.csv` |
| `scripts/dump_curves.py` | Extracts per-epoch validation and training CER from each run's TensorBoard logs into `results_curves.json` |
| `scripts/fig_training_curves.py` | Training-curve chart, from `results_curves.json` |
| `queue.txt` | Hydra overrides for the queued runs (R09–R27) |
| `runs/RXX/` | Each run's full resolved config (`hydra_configs/config.yaml`, for every run including R01–R08) and evaluation results (`eval_val.json`, `eval_test.json`) |
| `results_{val,test}.csv`, `results_cpu.csv`, `results_curves.json` | Aggregated results and per-epoch training curves |
| `paper/` | Figures and tables used in the report |

Trained checkpoints (about 1.4 GB) and raw TensorBoard logs are not in the repository; they are available on request.

## Reproducing

Set up the environment and data as described in [`README_upstream.md`](README_upstream.md), with the single-user data under `data/` and the 6-gram character language model at `models/lm/wikitext-103-6gram-charlm.bin`.

Train a run with the settings in its saved config (`runs/RXX/hydra_configs/config.yaml`; the overrides for R09–R27 are also listed in `queue.txt`). For example, the baseline:

```bash
python -m emg2qwerty.train user=single_user trainer.accelerator=gpu trainer.devices=1 hydra.run.dir=runs/R01
```

Then evaluate, benchmark, and plot:

```bash
python scripts/evaluate.py --runs all --split val                         # greedy, whole validation session
python scripts/evaluate.py --runs all --split test --beam --workers 14    # test, greedy + beam search with LM
python scripts/benchmark_cpu.py                                           # CPU cost of the causal models
python scripts/make_figures.py                                            # latency and sensing figures, tables
python scripts/fig_lm_slope.py                                            # greedy vs. LM chart
python scripts/dump_curves.py                                             # training curves from runs/*/lightning_logs
python scripts/fig_training_curves.py                                     # training-curve chart
```

All model selection used the validation session. The training script also scores the test session after each run, but those scores weren't used; all the reported test numbers come from one final evaluation.