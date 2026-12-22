"""Check transfer on actual late tied outcomes. Associational with selection into strikeouts and contact."""

from pathlib import Path
import os
import numpy as np
import pandas as pd


def main():
    global \
        bases, \
        cache, \
        cols, \
        den, \
        denom, \
        draws, \
        f, \
        games, \
        gap, \
        ids, \
        label, \
        late, \
        name, \
        num, \
        out, \
        p, \
        period, \
        prob, \
        q, \
        rng, \
        root, \
        row, \
        rows, \
        t, \
        w, \
        y, \
        z
    root = Path(
        os.environ.get(
            "SABR_CASE_ROOT", str(Path(__file__).resolve().parents[3] / "work/case_study")
        )
    )
    out = root / "output"
    cache = root / "work"
    cols = "year game_id group cell inning bottom scheduled margin any_run one win primary_outcome".split()
    t = pd.concat(
        [pd.read_parquet(cache / f"halves_{y}.parquet", columns=cols) for y in range(2015, 2026)]
    )
    late = t[(t.inning >= t.scheduled) & t.bottom.eq(1) & t.margin.eq(0) & t.cell.between(12, 15)]
    rows = []
    rng = np.random.default_rng(22091)
    for label, period in [
        ("prior", late.year.lt(2025)),
        ("recent", late.year.between(2021, 2024)),
        ("test", late.year.eq(2025)),
    ]:
        for bases in [0, 4, 5, 6, 7]:
            z = late[period & (late.cell == 8 + bases if bases else True)]
            row = dict(
                period=label,
                configuration="any_R3" if not bases else f"bases_{bases}",
                n=len(z),
                games=z.game_id.nunique(),
                ibb=int(z.group.eq("IBB").sum()),
            )
            ids, games = pd.factorize(z.game_id)
            w = rng.poisson(1.0, (3000, len(games)))
            prob = {}
            for name in ["K", "C", "HR"]:
                f = z.group.eq(name).to_numpy()
                y = z.any_run.to_numpy()[f]
                row[name + "_n"] = f.sum()
                row[name + "_scores"] = int(y.sum())
                row[name + "_any"] = y.mean() if len(y) else np.nan
                row[name + "_one"] = z.loc[f, "one"].mean()
                num = w[:, ids[f]] @ y
                den = w[:, ids[f]].sum(axis=1)
                prob[name] = np.divide(num, den, out=np.full(len(w), np.nan), where=den > 0)
            denom = row["C_any"] - row["K_any"]
            row["r"] = (1 - row["C_any"]) / denom if denom > 0 else np.nan
            gap = prob["C"] - prob["K"]
            draws = (1 - prob["C"]) / np.where(gap > 0, gap, np.nan)
            row["valid_draws"] = np.isfinite(draws).sum()
            row["total_draws"] = len(draws)
            for q in (5, 95):
                row[f"r_p{q}"] = np.nanpercentile(draws, q) if np.isfinite(draws).any() else np.nan
            rows.append(row)
    p = pd.DataFrame(rows)
    p.to_csv(out / "late_check.csv", index=False)
    print(
        p[
            [
                "period",
                "configuration",
                "n",
                "ibb",
                "K_n",
                "C_n",
                "K_any",
                "C_any",
                "r",
                "r_p5",
                "r_p95",
                "valid_draws",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )
