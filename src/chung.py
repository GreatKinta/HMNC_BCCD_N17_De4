import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "results" / "figures"
TAB = ROOT / "results" / "tables"
CACHE = ROOT / "results" / "cache"
for _p in (FIG, TAB, CACHE):
    _p.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"font.size": 11, "axes.grid": True, "grid.alpha": .3, "figure.dpi": 100, "savefig.dpi": 160})

def savefig(name):
    plt.tight_layout()
    plt.savefig(FIG / f"{name}.png")
    plt.close("all")

def save_table(name, df):
    df.to_csv(TAB / f"{name}.csv", index=False)

def save_json(name, obj):
    def conv(o):
        if isinstance(o, (np.integer,)): return int(o)
        if isinstance(o, (np.floating,)): return float(o)
        if isinstance(o, (np.bool_,)): return bool(o)
        if isinstance(o, np.ndarray): return o.tolist()
        raise TypeError(type(o))
    (TAB / f"{name}.json").write_text(json.dumps(obj, default=conv, ensure_ascii=False, indent=1))
