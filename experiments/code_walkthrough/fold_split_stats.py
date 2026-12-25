"""Per-fold sizes and class counts of the 10-fold split used for NOAM cfg 21 (no training), plus data availability
per source. For the code-walkthrough slides (dataset / train-test split).
Run in the reference environment, from the repository root:
    bash experiments/reference_env/run_ref.sh experiments/code_walkthrough/fold_split_stats.py
Output: experiments/results/ref/code_walkthrough/fold_split_stats.json
"""
import json
import sys
from pathlib import Path

_HERE = Path(__file__).resolve()
CODE = _HERE.parents[2]
sys.path[:0] = [str(CODE), str(CODE / "experiments"), str(_HERE.parent)]

from sklearn.model_selection import KFold                          # noqa: E402
from lung_helpers import get_training_data                         # noqa: E402
from common.data_setup import load_all                             # noqa: E402
from nlp_verify.nlp_modality import add_nlp_modality               # noqa: E402
from pipeline import spec                                          # noqa: E402

ctx = load_all()
add_nlp_modality(ctx)
label, mods, ftype, params = spec("noam", 21)
frames, mask, labels = get_training_data(mods, ctx.modality_dict, ctx.modality_MASK, ctx.df_outcomes)
y = labels["label"]
out = {"config": label, "modalities": mods, "n": int(len(y)), "n_nonresp": int(y.sum()), "n_resp": int((y == 0).sum()),
       "available_per_source": {m: int(mask[m].sum()) for m in mask.columns},
       "first_index": list(map(str, labels.index[:3])), "folds": []}
for k, (tr, te) in enumerate(KFold(n_splits=10, random_state=0, shuffle=True).split(labels.index)):
    yt, yv = y.iloc[tr], y.iloc[te]
    out["folds"].append({"fold": k, "n_train": len(tr), "n_test": len(te), "train_nonresp": int(yt.sum()),
                         "train_resp": int((yt == 0).sum()), "test_nonresp": int(yv.sum()), "test_resp": int((yv == 0).sum()),
                         "test_has_P-0004476": "P-0004476" in set(labels.index[te])})
dst = CODE / "experiments" / "results" / "ref" / "code_walkthrough" / "fold_split_stats.json"
dst.write_text(json.dumps(out, indent=1), encoding="utf-8")
print(json.dumps(out, indent=1))
