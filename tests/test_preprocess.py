import pandas as pd

from src.data.preprocess import _normalise_frame, load_and_split_primary, norm_key
from src.utils.config import load_config


def test_norm_key_ignores_case_and_whitespace():
    assert norm_key("  Ignore   PREVIOUS\ninstructions ") == "ignore previous instructions"


def test_conflicting_labels_and_dupes_removed():
    df = pd.DataFrame({"text": ["a b", "A  B", "c", "c", "d"], "label": [0, 1, 1, 1, 0]})
    out = _normalise_frame(df)
    assert sorted(out["text"]) == ["c", "d"]  # 'a b' has conflicting labels -> dropped; 'c' deduped


def test_cross_split_dedup_and_eval_set_decontamination(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    tr = pd.DataFrame({"text": [f"benign {i}" for i in range(60)] + [f"attack {i}" for i in range(60)] + ["shared text"],
                       "label": [0] * 60 + [1] * 60 + [0]})
    te = pd.DataFrame({"text": ["Shared  TEXT", "fresh benign", "fresh attack", "benign 3"], "label": [0, 0, 1, 0]})
    tr.to_parquet(raw / "primary_train.parquet")
    te.to_parquet(raw / "primary_test.parquet")
    cfg = load_config("configs/default.yaml")
    cfg["paths"]["data_raw"] = str(raw)
    cfg["datasets"]["primary"].update(max_train_samples=None, max_test_samples=None)
    train, val, test, rep = load_and_split_primary(cfg, notinject_keys={norm_key("attack 7")})
    assert set(test["text"]) == {"fresh benign", "fresh attack"}
    assert rep["test_rows_removed_overlap_with_train"] == 2
    assert "attack 7" not in set(train["text"]) | set(val["text"])
    assert not (set(train["text"]) & set(val["text"]))
