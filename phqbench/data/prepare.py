"""Raw files -> data/prepared/<ds>/ (windows, history, split, 28-day sensors).

    python -m phqbench.data.prepare --dataset ces
    python -m phqbench.data.prepare --dataset all
"""
from __future__ import annotations

import argparse

from phqbench.config import DATASETS, max_score, threshold
from phqbench.data.windows import write_dataset


def prepare(ds: str) -> dict:
    if ds == "corona_health":
        from phqbench.data import corona
        d = corona.load()
    else:
        from phqbench.data import ces_globem
        d = ces_globem.load(ds)
    extra = {"modalities": d.pop("modalities")} if "modalities" in d else {}
    return write_dataset(ds, **d, max_score=max_score(ds), threshold=threshold(ds), **extra)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=[*DATASETS, "all"], required=True)
    a = ap.parse_args(argv)
    for ds in DATASETS if a.dataset == "all" else [a.dataset]:
        prepare(ds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
