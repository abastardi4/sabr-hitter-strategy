"""From-scratch historical run prices. Read no fitted models, grid scenarios, hitter policies or saved predictions."""

from sabr_strategy.historical import interval, solve
from pathlib import Path
import os
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.isotonic import IsotonicRegression


def weights(era, u):
    extra = u[(u.inning > u.scheduled) & u.automatic_runner].drop_duplicates("game_id")
    tie = float(extra.home_win.mean())
    curves.append(
        dict(
            era=era,
            state="home_if_tied_after_regulation",
            end_margin=0,
            n=len(extra),
            empirical=tie,
            wp=tie,
        )
    )
    w = {}
    for k in (0, 1, 2):
        r = np.arange(11)
        w[f"home_down_{k}"] = (r > k).astype(float) + tie * (r == k)
    for i in (3, 9):
        e = u[(u.scheduled == 9) & (u.inning == i) & u.bottom.eq(0) & u.complete].drop_duplicates(
            "game_id"
        )
        e = e.loc[e.end_margin >= 0]
        g = e.groupby(e.end_margin.clip(upper=4)).win.agg(["mean", "size"])
        assert len(g) == 5
        v = IsotonicRegression(increasing=True).fit_transform(
            np.arange(5), g["mean"].to_numpy(), sample_weight=g["size"].to_numpy()
        )
        name = f"away_tied_top_{i}"
        w[name] = v[np.minimum(np.arange(11), 4)]
        for j in range(5):
            curves.append(
                dict(
                    era=era,
                    state=name,
                    end_margin=j,
                    n=g["size"].iloc[j],
                    empirical=g["mean"].iloc[j],
                    wp=v[j],
                )
            )
    return w


def main():
    global \
        M, \
        _, \
        a, \
        arrays, \
        b, \
        boot, \
        c, \
        cache, \
        ch, \
        ck, \
        counts, \
        curves, \
        d, \
        era, \
        game, \
        gi, \
        ids, \
        item, \
        j, \
        k, \
        key, \
        labels, \
        m, \
        mask, \
        masks, \
        mat, \
        matrices, \
        measure, \
        mix, \
        name, \
        nr, \
        nref, \
        one, \
        out, \
        points, \
        prices, \
        quant, \
        recipe, \
        ref, \
        rng, \
        root, \
        row, \
        rows, \
        s, \
        sol, \
        stability, \
        start, \
        state, \
        t, \
        table, \
        targets, \
        totals, \
        u, \
        v, \
        w, \
        weights_g, \
        width, \
        wp, \
        y, \
        z
    root = Path(
        os.environ.get(
            "SABR_CASE_ROOT", str(Path(__file__).resolve().parents[3] / "work/case_study")
        )
    )
    out = root / "output"
    cache = root / "work"
    t = pd.concat(
        [
            pd.read_parquet(
                cache / f"halves_{y}.parquet",
                columns="year game_id inning bottom scheduled automatic_runner home_win end_margin win complete donor_half group fair contact_type primary_outcome cell remaining any_run one one_if_tied_last".split(),
            )
            for y in range(2015, 2025)
        ],
        ignore_index=True,
    )
    assert t.year.max() == 2024
    curves = []
    prices = []
    points = []
    stability = []
    for era, start in [("full", 2015), ("recent", 2021)]:
        u = t[t.year >= start]
        w = weights(era, u)
        d = u[u.donor_half].copy()
        d["state_any"] = d.any_run
        d["state_one"] = d.one
        for k, v in w.items():
            d[k] = v[np.minimum(d.remaining.to_numpy(), 10)]
        targets = ["remaining", "state_any", "state_one", "one_if_tied_last"] + list(w)
        labels = [
            "K",
            "HR",
            "C",
            "BB",
            "ground_ball",
            "fly_ball",
            "line_drive",
            "popup",
            "GDP",
            "single",
            "extra_base_hit",
            "IBB",
            "all",
        ]
        masks = (
            [d.group.eq(k) for k in labels[:4]]
            + [d.group.eq("C") & d.contact_type.eq(k) for k in labels[4:8]]
            + [
                d.primary_outcome.eq("grounded_into_double_play"),
                d.primary_outcome.eq("single") & d.fair,
                d.primary_outcome.isin(["double", "triple"]) & d.fair,
                d.group.eq("IBB"),
                np.ones(len(d), bool),
            ]
        )
        mix = d.cell.value_counts(normalize=True).sort_index().to_numpy()
        arrays = []
        for k, mask in zip(labels, masks, strict=True):
            z = d.loc[mask, ["cell"] + targets].groupby("cell")
            table = z[targets].mean().reindex(range(24))
            counts = z.size().reindex(range(24), fill_value=0)
            arrays.append(table)
            nref = mix @ table.remaining if np.isfinite(table.remaining).all() else np.nan
            for c, row in table.iterrows():
                prices.append(
                    dict(
                        era=era,
                        event=k,
                        outs=c // 8,
                        bases=c % 8,
                        n=counts.loc[c],
                        schedule_weight=mix[c],
                        standardized_runs=nref,
                        **row.to_dict(),
                    )
                )
        a = np.stack([b.to_numpy() for b in arrays], axis=1)
        ref = mix @ a[:, :, 0]
        for state in w:
            wp = a[:, :, targets.index(state)]
            one = a[:, :, 3 if state == "home_down_0" else 2]
            for recipe, ck, ch in [
                ("ordinary", 2, 2),
                ("ground_for_K_fly_for_HR", 4, 5),
                ("ground_for_both", 4, 4),
                ("fly_for_both", 5, 5),
                ("line_for_K_fly_for_HR", 6, 5),
                ("popup_for_K_fly_for_HR", 7, 5),
            ]:
                s = solve(wp, one, np.broadcast_to(ref, wp.shape), ck, ch)
                for c in range(24):
                    points.append(
                        dict(
                            era=era,
                            state=state,
                            outs=c // 8,
                            bases=c % 8,
                            replacement=recipe,
                            k_to=labels[ck],
                            hr_to=labels[ch],
                            wp_k=wp[c, 0],
                            wp_hr=wp[c, 1],
                            wp_ck=wp[c, ck],
                            wp_ch=wp[c, ch],
                            one_k=one[c, 0],
                            one_hr=one[c, 1],
                            one_ck=one[c, ck],
                            one_ch=one[c, ch],
                            any_per_k=a[c, ck, 1] - a[c, 0, 1],
                            any_per_hr_lost=a[c, ch, 1] - a[c, 1, 1],
                            walk_to_contact_wp=wp[c, ck] - wp[c, 3],
                            **{k: v[c] for k, v in s.items()},
                        )
                    )
        if era == "recent":
            continue
        m = d[d.group.isin(["K", "HR", "C"])]
        game, ids = pd.factorize(m.game_id)
        gi = m.cell.to_numpy() * 3 + pd.Index(["K", "HR", "C"]).get_indexer(m.group)
        measure = np.column_stack(
            [np.ones(len(m)), m.remaining, m.one, m.one_if_tied_last] + [m[z] for z in w]
        )
        width = measure.shape[1]
        matrices = [
            csr_matrix((measure[:, j].astype(float), (gi, game)), shape=(72, len(ids)))
            for j in range(width)
        ]
        rng = np.random.default_rng(58391)
        boot = []
        for _ in range(20):
            weights_g = rng.poisson(1.0, size=(len(ids), 50)).astype(float)
            totals = np.stack([(mat @ weights_g).T for mat in matrices], axis=-1).reshape(
                50, 24, 3, width
            )
            assert totals[:, :, :, 0].min() > 0
            boot.append(totals[:, :, :, 1:] / totals[:, :, :, 0:1])
        M = np.concatenate(boot)
        nr = np.broadcast_to((mix @ M[:, :, :, 0])[:, None, :], M[:, :, :, 0].shape)
        for j, state in enumerate(w):
            sol = solve(M[:, :, :, 3 + j], M[:, :, :, 2 if j == 0 else 1], nr, 2, 2)
            for c in range(24):
                item = dict(
                    state=state,
                    outs=c // 8,
                    bases=c % 8,
                    draws=len(M),
                    open_share=sol["open_window"][:, c].mean(),
                    positive_slope_share=(sol["wp_per_k"][:, c] > 0).mean(),
                )
                for key in ["win_break_even", "joint_lower", "joint_upper"]:
                    y = sol[key][:, c]
                    for quant in [5, 50, 95]:
                        item[key + "_p" + str(quant)] = np.nanpercentile(y, quant)
                stability.append(item)
        print("Bootstrapped", len(ids), "games.", flush=True)
    for name, rows in [
        ("event_prices", prices),
        ("state_frontiers", points),
        ("price_uncertainty", stability),
        ("continuation_prices", curves),
    ]:
        pd.DataFrame(rows).to_csv(out / f"{name}.csv", index=False)
    print("State frontiers", len(points), flush=True)
