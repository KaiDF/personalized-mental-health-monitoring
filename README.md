# PHQ Forecasting Baselines

Baselines for forecasting a person's next depression / anxiety questionnaire score from passive smartphone and
wearable sensing plus their previous self-reports, on three longitudinal datasets: **CES** and **GLOBEM** (PHQ-4,
0-12) and **Corona Health** (PHQ-9, 0-27).

## Task and setting

- **Window.** Each questionnaire report on day *t* is one forecasting window. A window is kept only if the same person
  has a report in W1 = [t-13, t-7]; the most recent one there is the *anchor* score *a*.
- **Split.** Within each user, windows are sorted by time and split 70 / 10 / 20 into train / val / test.

  | | train | val | test |
  |---|---:|---:|---:|
  | CES | 15,241 | 2,194 | 4,421 |
  | GLOBEM | 1,907 | 376 | 867 |
  | Corona Health | 4,365 | 661 | 1,903 |

- **Inputs** (identical for every baseline; the fixed 28-day window of the GLOBEM paper):
  - **Sensors:** the 28 days up to *t* (weeks W0 to W3).
  - **History:** only the scores of weeks W1 to W3. Week *j* is [t-7j-6, t-7j], and its score is the most recent
    report in it. Scores are divided by the scale maximum; an empty week is 0 and gets a 0/1 mask.
  - No other history information (days, counts, user id) is used.
- **Target.** The total score, as one class out of 13 (PHQ-4) or 28 (PHQ-9).
- **Training and selection.** Every candidate is fitted on train only and selected on val (macro-F1); the selected
  model predicts test once. Classifiers use balanced class weights. Seeds 42, 43, 44 (LLMs: 42).

Setting B for the LLM baselines (following DyCon): the prompt sees the daily sensors of the last 7 days and only the
anchor report with its age in days.

## Baselines

| Group | Models | Module |
|---|---|---|
| Standard ML | Logistic Regression, Decision Tree, Random Forest, SVM, XGBoost, LightGBM | `phqbench/baselines/standard.py` |
| Standard DL | MLP, TCN, LSTM-Attention, Transformer | `phqbench/baselines/standard.py` |
| SOTA ML | Wang 2018, Saeb 2015, Chikersal 2021 (GLOBEM re-implementations) | `phqbench/baselines/sota_ml.py` |
| SOTA DL | GLOBEM 1D-CNN ERM, GLOBEM Reorder, CHASE'26 PatchTST (regression head, and a normal head for a score distribution) | `phqbench/baselines/sota_dl.py` |
| LLM, training-free | Health-LLM, Englhardt 2024, DyCon (OpenAI-compatible API) | `phqbench/baselines/llm.py` |
| LLM, trained (Qwen3-4B) | Liu 2023 (prompt tuning), TimeSRL (two-stage GRPO) | `phqbench/baselines/liu_pt.py`, `timesrl*.py` |

Each module's docstring lists the original code or paper it follows and every adaptation made to fit the shared
setting.

## Installation

```
pip install -r requirements.txt
```

Python 3.10+. GPU training uses PyTorch with CUDA. vLLM and peft are needed only for TimeSRL.

## Usage

1. **Data.** Download the datasets and arrange the files as described in [`data/README.md`](data/README.md). Then:

   ```
   python -m phqbench.data.prepare --dataset all
   ```

2. **Standard and SOTA baselines.** Results are written to `results/<dataset>/<model>/seed<seed>/`.

   ```
   python -m phqbench.run --dataset globem --models standard --device cuda
   python -m phqbench.run --dataset globem --models sota_ml,sota_dl --device cuda
   ```

3. **Training-free LLM baselines.** Copy `.env.example` to `.env` and set the endpoint, then:

   ```
   python -m phqbench.run --dataset globem --models llm --llm-model deepseek-v4.1-flash-1017
   ```

4. **Liu 2023** (GPU). Learning rates 0.066 / 0.02 / 0.005 for CES and GLOBEM; 0.005 only for Corona Health.

   ```
   python -m phqbench.baselines.liu_pt prepare --dataset globem
   python -m phqbench.baselines.liu_pt train --data results/prompts/liu2023/globem --out runs/liu_globem_lr0.005 --lr 0.005
   python -m phqbench.baselines.liu_pt collect --dataset globem --run runs/liu_globem_lr*
   ```

5. **TimeSRL** (GPU, vLLM).
   - CES and GLOBEM train one model per PHQ-4 subscale; Corona Health trains one model on the PHQ-9 total.
   - The checkpoint is selected on val MAE (`step<n>/pred_val.jsonl`), and the selected checkpoint then predicts test.

   ```
   python -m phqbench.baselines.timesrl --dataset globem
   python -m phqbench.baselines.timesrl_grpo --data results/prompts/timesrl/globem --task anxiety --out runs/grpo_globem_anxiety
   python -m phqbench.baselines.timesrl_infer --data results/prompts/timesrl/globem --splits test --task anxiety \
       --lora runs/grpo_globem_anxiety/step<n> --out runs/grpo_globem_anxiety/test_step<n>
   python -m phqbench.baselines.timesrl --dataset globem --collect runs/grpo_globem_anxiety <n> runs/grpo_globem_depression <m>
   ```

   For CES, the train / val prompts were subsampled with `--subsample train=3456,val=384`. Training ran for 1 epoch on
   CES and Corona Health.

6. **Evaluation.** This writes the test table to `results/tables/<dataset>.csv`.

   ```
   python -m phqbench.evaluate --dataset globem
   ```

   - **Metrics:** MAE, exact accuracy, Macro-F1 over all scores, Change-F1 (direction of *y - a*: down / same / up),
     deterioration recall and F1, and the false-alarm rate. A deterioration is *a < T <= y*, with T = 6 for PHQ-4 and
     10 for PHQ-9.
   - **Readouts** for models with a score distribution:
     - *argmax:* the most probable score.
     - *risk10:* thresholds on P(y >= T) set to a 10% false-alarm budget on val.
   - LLMs and the PatchTST regressor are evaluated on their own predictions.

## Layout

```
phqbench/
  config.py        paths (PHQ_DATA_DIR, PHQ_RESULTS_DIR) and dataset constants
  data/            raw files -> windows, history, split, 28-day sensors
  inputs.py        the shared input setting
  models/          standard ML / DL models and training loops
  baselines/       all baselines
  metrics.py       selection metric, readouts, paper metrics
  run.py           entry point for the standard / SOTA / API-LLM baselines
  evaluate.py      test tables
data/README.md     dataset sources and expected files
```

## TODO

- [x] Baselines: data preparation, the shared input setting, all baselines and evaluation
- [ ] Code of our method (being organized)

## Acknowledgements

The re-implementations follow:
- the GLOBEM platform (github.com/UW-EXP/GLOBEM), including its `permutations_hamming_max_200.npy`;
- the DyCon prompts (github.com/seun9wanjin/DyCon, copied verbatim in `phqbench/baselines/dycon_prompt.py`);
- Health-LLM (github.com/mitmedialab/Health-LLM);
- classification-to-clinical (github.com/ubicomplab/classification-to-clinical);
- I-HOPE (github.com/roycmeghna/I-HOPE);
- the CHASE'26 PatchTST experiments.

Please cite the original works when using these baselines.

## License

To be decided.
