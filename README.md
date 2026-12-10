# HistoGym

HistoGym is a benchmark for navigating whole-slide pathology images under an observation budget.
An agent starts from a window on the image pyramid, pans and zooms, and has to reach a tumour tile at 20× magnification.
Its cost is the number of tiles it views.
The benchmark compares six families of methods with the recorded viewing of nineteen pathologists on the same slides.

This repository holds the environment, the baseline methods, the evaluation windows and the evaluation records of the paper

> Z.-B. Liu, Y. Zhang, J. Shen, J. Wang, Q. Liu, and C. Li, "HistoGym: Benchmarking Whole-Slide Navigation Agents Against Pathologists under an Observation Budget," 2026.
> <!-- TODO(after the arXiv announcement): add the arXiv link here and the identifier in the BibTeX entry below -->

Version 2.0 replaces the 2024 preprint (arXiv:2408.08847) and its code. See [Relation to the 2024 version](#relation-to-the-2024-version).

## Install

```bash
pip install histogym                # the environment only
pip install "histogym[rl]"          # plus what the trained agents, classifiers and statistics need
```

To run the experiments, clone the repository, because the scripts, configs and window tables are not part of the package:

```bash
git clone https://github.com/zhibo-liu/histogym && cd histogym
conda env create -f envs/historl.yml && conda activate historl    # Python 3.11, PyTorch 2.5.1 (CUDA 12.4)
pip install -e ".[rl,encoders,vlm,dev]"
```

`envs/historl.lock.txt` lists the exact package versions used for the paper.

## Quick start

```python
import gymnasium as gym
import histogym  # registers HistoGym-v0

env = gym.make(
    "HistoGym-v0",
    img_path="data/camelyon16-full/tumor_001.tif",   # a whole-slide image
    xml_path="data/camelyon16-full/tumor_001.xml",   # its lesion polygons (CAMELYON XML format)
    tile_size=256,
    target_offset=1,     # the target level is one below the highest magnification (about 20x)
    levels=5,            # the starting window spans 5 pyramid levels (about 2 mm); None = the whole slide
    max_step=20,
)
obs, info = env.reset(seed=0)
for _ in range(20):
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
    if terminated or truncated:
        break
```

The seven actions are: 0 up, 1 down, 2 left, 3 right, 4 zoom in, 5 zoom out, 6 stay.
With `obs_mode="pixel"` the observation is `{"image", "pos"}`. With `obs_mode="feature"` it is `{"feature", "pos"}` plus, optionally, the features of the tiles each action would lead to (`obs_context="afterstate"`); this is the setting of the paper and needs a feature cache (see below).
An episode succeeds when the agent is on a tile of the target level whose overlap with the lesion is at least the threshold of the lesion's size class.

## The task in the paper

| Axis | Values |
|---|---|
| Starting window | 0.25, 0.5, 1, 2, 4, 8, 16, 32 mm and the whole slide (`levels` = 2 … 9 and `null`) |
| Lesion size | macro-metastasis, micro-metastasis, isolated tumour cells |
| Evaluation table | `splits/c16-eval-windows.csv`: at most two windows per slide and window size, 698 windows, shared by every method and seed |
| Cost | `tiles_observed`: the number of distinct tiles a method has viewed |

Every window in the tables was checked to be solvable: a breadth-first search over the agent's moves reaches a success tile from the starting position (`splits/*-solvable.csv`).

## Data

No slides are distributed here. Download them from their owners:

| Data | Used for | Source | Licence |
|---|---|---|---|
| CAMELYON16 | training and evaluation (98 training and 47 evaluation slides with a lesion) | <https://camelyon16.grand-challenge.org> | CC0 |
| Camelyon+ | corrected lesion polygons and the four-class slide labels | Ling et al., *Scientific Data*; ScienceDB doi:10.57760/sciencedb.16442 | CC0 |
| CAMELYON17 | evaluation on other centres | <https://camelyon17.grand-challenge.org> | CC0 |
| PANDA (Radboud subset) | second organ | <https://www.kaggle.com/c/prostate-cancer-grade-assessment> | CC BY-SA-NC 4.0 |
| PathoGaze1.0 | recorded viewing of pathologists on CAMELYON16 | <https://go.osu.edu/pathogaze> | see the dataset page |

Then prepare the folders and the tables:

```bash
python scripts/convert_camelyon_plus.py --root data/camelyon-plus --out_dir splits   # labels and name mapping (already in splits/)
python scripts/make_split.py --set c16            # links the slides into data/camelyon16-full/ (splits/c16.csv is already here)
python scripts/extract_features.py --split_csv splits/c16.csv --tile_size 256 --target_offset 1 \
    --encoder virchow2 --out ~/data/features/historl                                 # feature cache, one .h5 per slide
```

The split, solvable-window and evaluation-window tables of the paper are in `splits/`, so only the links and the feature cache have to be made.
Encoders: `resnet50`, `gigapath-flash`, `virchow2`. The pretrained encoders are gated on Hugging Face; accept their licences there first.
The feature caches of the paper (about 25 GB) are not distributed, because the licences of some encoders do not allow it.

The polygons that `scripts/panda_masks_to_xml.py` derives from the PANDA masks are not distributed either; run the script on your own copy of PANDA.

## Running the methods

All commands are run from the repository root. `configs/ppo_l{3,5,7,null}.yaml` and `configs/curve/ppo_l{2,4,6,8,9}.yaml` are the configs for the nine window sizes.

| Method in the paper | Command |
|---|---|
| Random walk, oracle | `python scripts/run_policy.py --config configs/ppo_l5.yaml --policy random` (or `bfs`) `--split val --eval_windows splits/c16-eval-windows.csv --out out.csv` |
| PPO, recurrent PPO, DQN, QR-DQN | `python scripts/benchmark.py --grid configs/benchmark-main.yaml --dry_run` (then `--run`, then `--collect`); a single run: `python scripts/train_agent.py --algo ppo --config configs/ppo_l5.yaml --encoder virchow2 --seed 0` |
| PPO, tuned | `python scripts/benchmark.py --grid configs/benchmark-tuned.yaml --run` |
| Behaviour cloning, DAgger | `python scripts/train_bc.py --expert bfs --config configs/ppo_l5.yaml --encoder virchow2 --seed 0 --dagger_rounds 0 --name bc-bfs-virchow2-l5-s0` (`--dagger_rounds 4` for DAgger); all window sizes: `bash scripts/il_ladder46.sh` |
| VLM agents | `python scripts/run_vlm.py --provider qwen --levels 5 --interface step --prompt navigate-7` (`--provider deepseek`); all window sizes: `bash scripts/vlm_ladder46.sh qwen` |
| Surprise scan | `python scripts/run_policy.py --config configs/ppo_l5.yaml --encoder virchow2 --policy surprise-scan --lam 2 --split val --eval_windows splits/c16-eval-windows.csv --out out.csv` |
| Tile classifiers (needed by the next three rows) | `python scripts/train_classifiers.py --encoder virchow2 --out results/classifiers --csv results/classifiers/virchow2.csv`, or download them (see [WEIGHTS.md](WEIGHTS.md)) |
| Classifier descent | `python scripts/run_policy.py … --policy classifier-descent` |
| Beam, width 2 or 8 | `python scripts/run_policy.py … --policy classifier-beam --beam 2` |
| Coarse level + descent | `python scripts/run_policy.py … --policy exhaustive-level --k 2` |
| 20× tile scorer | `python scripts/run_policy.py … --encoder gigapath-flash --policy exhaustive` |
| ABMIL, top-5 | `python scripts/train_abmil.py`, then `python scripts/run_policy.py … --policy abmil --k 5 --abmil_model results/abmil/virchow2-abmil.pt` |
| Tuned PPO + scores, + four children, + both | `python scripts/benchmark.py --grid configs/benchmark-cls.yaml --run`, `configs/benchmark-close-C.yaml`, `configs/benchmark-z4cls.yaml` |
| All reference methods, all window sizes | `bash scripts/paper_references.sh` and `bash scripts/refs_ladder45.sh` |

The VLM agents read the provider settings from environment variables: `<PROVIDER>_API_KEY`, `<PROVIDER>_BASE_URL`, `VLM_<PROVIDER>_MODEL` and, as a spending limit in US dollars, `VLM_<PROVIDER>_CAP_USD`. Some shell scripts `source` a private key file before they start; replace that line with your own way of setting these variables.

To build the tables of results from the per-episode records:

```bash
python scripts/lesion_class.py --out records/my-run --tiers all --methods all   # success rate by window size and lesion size
python scripts/tiles_ladder.py --out records/my-run                             # tiles viewed
python scripts/paper_stats.py --help                                            # confidence intervals and paired tests
```

## Records of the paper

`records/` holds the tables behind every number of the paper, one folder per experiment (named by date).

| In the paper | Records |
|---|---|
| Main results table and the figure of success against window size | `records/2026-12-01-lesion-ladder-examples/lesion-ladder.csv` (success rates), `tiles-ladder.csv` (tiles viewed), `records/2026-10-03-human-reference/human-summary.csv` (pathologists) |
| Figure of success against tiles viewed | `records/2026-11-10-cluster-ci/paper-ci-main-cluster.csv`, `records/2026-10-14-paper-gaps/pareto-points-with-new.csv` |
| Figure on why the divide appears | `records/2026-12-01-lesion-ladder-examples/cd-vs-ppo.csv`, `records/2026-10-08-visuals-probes/probes/`, `records/2026-10-14-paper-gaps/policies/` |

The other folders, by subject:

| Folder | Subject |
|---|---|
| `2026-09-29-scale`, `2026-09-29-encoders`, `2026-09-29-m1-final` | full CAMELYON16 and CAMELYON17 splits, the three encoders, first PPO runs |
| `2026-09-30-references`, `2026-10-02-main-table` | reference methods, DQN, QR-DQN and recurrent PPO, first main table |
| `2026-10-03-ablations` | other hospitals, reward, encoder and observation ablations |
| `2026-10-03-human-reference` | pathologists' viewing (summaries only) |
| `2026-10-08-visuals-probes` | linear probes of features and of the agents' hidden layers |
| `2026-10-13-panda-subset` | second organ (PANDA prostate biopsies) |
| `2026-10-14-paper-gaps`, `2026-10-15-jump-fix-and-close`, `2026-10-16-close-gaps` | beam search and coarse level + descent, tuned PPO, the four-children control |
| `2026-10-14-vlm-agent`, `2026-10-14-tuned-ladder-vlm-fill` | VLM agents |
| `2026-11-10-cluster-ci` | confidence intervals clustered by slide, paired tests |
| `2026-11-10-ppo-cls`, `2026-11-28-z4-cls` | tuned PPO given classifier scores, four children, or both |
| `2026-11-28-learned-strategies` | what the PPO agents learned to do |
| `2026-11-29-fill-ladder`, `2026-12-01-lesion-ladder-examples` | all methods at all nine window sizes, split by lesion size |

The per-episode records of the trained agents and of the VLM agents, the checkpoints and the classifiers are archived separately; see [WEIGHTS.md](WEIGHTS.md).
The per-reading tables derived from PathoGaze1.0 are not included. `scripts/pathogaze_to_grid.py` and `scripts/human_metrics.py` rebuild them from the dataset into `results/human/`; the scripts that compare with pathologists (`lesion_class.py`, `budget_curves.py`, `human_vs_agent_table.py`, `periphery.py`, `export_four_readers.py`, `plot_four_readers.py`) read `records/2026-10-03-human-reference/human-episodes.csv`, so copy the rebuilt table there first.

## Tests

```bash
pytest tests/
```

Tests that need slides, feature caches or run folders are skipped when these are missing.

## Notes on the code

- The environment id is `HistoGym-v0`; the package version is 2.0.0.
- Many comments and docstrings are in Chinese. They refer to internal design notes by number (for example "06 §3"); these notes are not part of the release. The paper is the reference for the design.
- Scripts import each other from `scripts/`, so run them as `python scripts/<name>.py` from the repository root.

## Relation to the 2024 version

The 2024 preprint (arXiv:2408.08847) introduced the seven-action interface. Its experimental results could not be reproduced because of an error in the tile geometry, and they should no longer be used. Version 2.0 keeps the interface only; the task definition, the benchmark, every experiment and every number are new. The old code remains at <https://github.com/XjtuAI/HistoGym> for the record.

## Licence

The code is released under the MIT licence (see [LICENSE](LICENSE)). The window tables in `splits/` and the records in `records/` are derived from CAMELYON16, CAMELYON17 and Camelyon+ (CC0) and from PANDA (CC BY-SA-NC 4.0; `splits/panda*.csv` and the PANDA records carry that licence). The slides and the pretrained encoders keep their own licences.

## Citation

```bibtex
@article{liu2026histogym,
  title   = {HistoGym: Benchmarking Whole-Slide Navigation Agents Against Pathologists under an Observation Budget},
  author  = {Liu, Zhi-Bo and Zhang, Yuchen and Shen, Jia and Wang, Jizhao and Liu, Qidong and Li, Chen},
  year    = {2026},
  note    = {arXiv preprint}
}
```
