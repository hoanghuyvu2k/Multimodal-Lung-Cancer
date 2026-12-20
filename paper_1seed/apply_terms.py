"""Apply the model and clinical-data names of config_labels.TERMS to the generated tables (run from paper_1seed/).
make_tables_single.py / make_surv21_tables.py apply them automatically through relabel(); this script updates
tables written earlier or by generators that do not call relabel()."""
from pathlib import Path
from config_labels import relabel_terms
for p in sorted(Path("tables").glob("*.tex")):
    s = p.read_text(encoding="utf-8"); t = relabel_terms(s)
    if t != s:
        p.write_text(t, encoding="utf-8"); print("updated", p)
