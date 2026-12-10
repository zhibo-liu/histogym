"""任务书 47-A：lesion_class.py 的默认输出与 41 版逐字节相同；--tiers all 的 class=all 与 46 的 ladder-all 一致。"""
import filecmp
import os
import subprocess
import sys

import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LC = "records/2026-11-10-cluster-ci/lesion-class.csv"
LA = "records/2026-11-29-fill-ladder/ladder-all.csv"


@pytest.mark.skipif(not os.path.exists(os.path.join(ROOT, LC)), reason="no 41 report")
def test_default_unchanged(tmp_path):
    subprocess.run([sys.executable, "scripts/lesion_class.py", "--out", str(tmp_path)], cwd=ROOT, check=True,
                   capture_output=True)
    assert filecmp.cmp(tmp_path / "lesion-class.csv", os.path.join(ROOT, LC), shallow=False)


def test_ladder_all_matches_46(tmp_path):
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    os.chdir(ROOT)
    import ladder47 as X
    ref = pd.read_csv(os.path.join(ROOT, LA)).set_index("method")
    for m in ("ppo-tuned", "classifier-descent", "vlm-qwen", "dagger-bfs"):
        for L in ("2", "7", "full"):
            col = "full" if L == "full" else "L" + L
            assert abs(X.window_scores(m, L).mean() - ref.loc[m, col]) <= 0.001
