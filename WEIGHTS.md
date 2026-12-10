# Weights and per-episode records

The weights and the per-episode evaluation records of the paper are archived on Zenodo, not in this repository.
Zenodo record: <https://doi.org/10.5281/zenodo.25035915>

| File | Contents | Unpack to |
|---|---|---|
| `histogym-2.0-classifiers.tar.gz` | tile and subtree classifiers on CAMELYON16 (logistic regressions on frozen features, `results/classifiers/`) and the ABMIL slide classifier (`results/abmil/`) | repository root |
| `histogym-2.0-checkpoints.tar.gz` | final checkpoints of the agents trained by reinforcement and imitation learning (`runs/<run>/checkpoint/*_final.zip`, Stable-Baselines3 format) | repository root |
| `histogym-2.0-episodes.tar.gz` | per-episode evaluation records of the trained agents (`runs/*/eval-final.csv`, `runs/*/log/eval_*_episodes.csv`), of the vision-language model agents (`results/vlm/`) and of the reference methods (`results/refs45/`) | repository root |

The classifiers and agents trained on PANDA are not included, because PANDA is licensed CC BY-SA-NC; `scripts/panda_references.sh` and `configs/benchmark-panda.yaml` retrain them.
The tile features are not distributed, because the licences of some encoders do not allow it.
`scripts/extract_features.py` recomputes them from the slides.

Unpack each archive in the repository root: `tar xzf histogym-2.0-classifiers.tar.gz`. Check the files against `SHA256SUMS` first.
The classifiers are Python pickles and the checkpoints contain pickled objects; load them only from this record.

To evaluate a checkpoint: `python scripts/eval_model.py --model runs/<run>/checkpoint/<name>_final.zip --split val` (see the script's header for the other options).
