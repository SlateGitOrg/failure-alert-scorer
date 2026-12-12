"""Plain-text tables and the per-asset timeline. No colour codes: output is CI-stable."""

from __future__ import annotations

import numpy as np
import pandas as pd

from failure_alert_scorer.cost import total_cost
from failure_alert_scorer.events import EventMetrics, classify_episodes, episodes_from_alerts
from failure_alert_scorer.pipeline import Run
from failure_alert_scorer.simulate import FAILURE_CODES

MODEL_LABELS = {"window": "window", "next24h": "next24h"}


def fmt_hour(hour: float) -> str:
    """Hour index as ``d012 08:00`` (day, hour of day)."""
    h = int(hour)
    return f"d{h // 24:03d} {h % 24:02d}:00"


def _pct(x: float) -> str:
    return "n/a" if np.isnan(x) else f"{100 * x:.0f}%"


def _days(hours: float) -> str:
    return "n/a" if np.isnan(hours) else f"{hours / 24:.1f}d"


def _table(header: list[str], rows: list[list[str]]) -> str:
    widths = [max(len(r[i]) for r in [header, *rows]) for i in range(len(header))]
    line = lambda cells: "  ".join(  # noqa: E731
        c.ljust(w) if i == 0 else c.rjust(w)
        for i, (c, w) in enumerate(zip(cells, widths, strict=True))
    )
    return "\n".join([line(header), line(["-" * w for w in widths]), *[line(r) for r in rows]])


def _metric_row(name: str, extra: list[str], m: EventMetrics) -> list[str]:
    return [
        name,
        *extra,
        f"{m.caught}/{m.n_failures}",
        str(m.late),
        str(m.missed),
        f"{m.false_per_100_asset_months:.1f}",
        f"{total_cost(m):,.0f}",
    ]


def format_header(run: Run) -> str:
    cfg = run.fleet.config
    lo, hi = run.split.bounds("test")
    test = run.evaluate("window", 2.0, "test")  # threshold above 1: no alerts, counts only
    return (
        f"Fleet: seed {cfg.seed}, {cfg.n_assets} assets, {cfg.days} days, "
        f"{len(run.fleet.failures)} failures.\n"
        f"Test period: days {lo // 24}-{hi // 24 - 1}, {test.n_failures} failures, "
        f"{test.asset_months:.1f} asset-months."
    )


def format_compare(run: Run, budget: float = 3.0) -> str:
    out = [format_header(run), ""]
    out.append(
        f"Same false-dispatch budget: threshold set so each model raises at most {budget:g} "
        "false episodes per 100 asset-months on the test rows."
    )
    rows, code_rows = [], []
    for name in ("window", "next24h"):
        thr = run.budget_threshold(name, budget)
        m = run.evaluate(name, thr)
        rows.append(_metric_row(name, [f"{run.row_auc(name, '24h'):.3f}", f"{thr:.4f}"], m))
        for code in FAILURE_CODES:
            c = m.by_code[code]
            code_rows.append(
                [name, code, str(c.n), str(c.caught), str(c.late), str(c.missed), _pct(c.recall)]
            )
    out.append(
        _table(
            [
                "model",
                "row AUC (24h)",
                "threshold",
                "caught >=48h",
                "late",
                "missed",
                "false/100 am",
                "cost",
            ],
            rows,
        )
    )
    out += [
        "",
        "Row AUC on the 24 h label ranks the models; event metrics rank them the other way.",
        "",
    ]
    out.append("Recall by failure code at that operating point:")
    out.append(
        _table(["model", "code", "failures", "caught >=48h", "late", "missed", "recall"], code_rows)
    )

    out += ["", "Cost-optimal threshold (chosen on validation, reported on test):"]
    opt_rows = []
    for name in ("window", "next24h"):
        point = run.optimal_threshold(name)
        m = run.evaluate(name, point.threshold)
        opt_rows.append(_metric_row(name, [f"{point.threshold:.4f}"], m))
    out.append(
        _table(
            ["model", "threshold", "caught >=48h", "late", "missed", "false/100 am", "cost"],
            opt_rows,
        )
    )
    return "\n".join(out)


def format_evaluate(run: Run, model: str, budget: float = 3.0) -> str:
    point = run.optimal_threshold(model)
    out = [format_header(run), ""]
    out.append(
        f"Model {model}: row AUC on its own label "
        f"{run.row_auc(model, 'window' if model == 'window' else '24h'):.3f}, "
        f"on the 24 h label {run.row_auc(model, '24h'):.3f}."
    )
    budget_thr = run.budget_threshold(model, budget)  # about 160 evaluate passes: once per run
    for title, thr in (
        (f"cost-optimal threshold {point.threshold:.4f} (validation argmin)", point.threshold),
        (
            f"budget threshold {budget_thr:.4f} "
            f"(<= {budget:g} false episodes per 100 asset-months)",
            budget_thr,
        ),
    ):
        m = run.evaluate(model, thr)
        out += ["", f"At {title}:"]
        out.append(f"  failures                  {m.n_failures}")
        out.append(f"  caught with >=48h warning {m.caught} ({_pct(m.recall)})")
        out.append(f"  late catches              {m.late} ({_pct(m.late_rate)})")
        out.append(f"  missed                    {m.missed} ({_pct(m.miss_rate)})")
        out.append(f"  false episodes            {m.false_episodes}")
        out.append(f"  false per 100 asset-months {m.false_per_100_asset_months:.1f}")
        out.append(
            f"  lead time median / p10    {_days(m.lead_median_hours)} / {_days(m.lead_p10_hours)}"
        )
        out.append(f"  test cost                 {total_cost(m):,.0f}")
        out.append("  by failure code:")
        for code in FAILURE_CODES:
            c = m.by_code[code]
            out.append(
                f"    {code:<10} n={c.n:<3} caught={c.caught:<3} late={c.late:<3} "
                f"missed={c.missed:<3} recall={_pct(c.recall)}"
            )
    return "\n".join(out)


def format_train(run: Run) -> str:
    out = [format_header(run), ""]
    rows = []
    for name in ("window", "next24h"):
        label = "window" if name == "window" else "24h"
        rows.append(
            [
                name,
                f"{run.train_rows[name]:,}",
                f"{run.train_positives[name]:,}",
                f"{run.row_auc(name, label, 'valid'):.3f}",
                f"{run.row_auc(name, label, 'test'):.3f}",
            ]
        )
    out.append(_table(["model", "train rows", "positives", "valid AUC", "test AUC"], rows))
    out.append("")
    out.append("AUC is measured on each model's own label.")
    return "\n".join(out)


def format_timeline(
    run: Run,
    asset: str,
    model: str = "window",
    threshold: float | None = None,
    budget: float = 3.0,
) -> str:
    """Alert episodes and failures for one asset.

    The default threshold is the one ``compare`` reports at the false-dispatch ``budget``, the
    operating point a planner would run; ``threshold`` overrides it.
    """
    ids = set(run.fleet.readings["asset_id"])
    if asset not in ids:
        raise ValueError(f"unknown asset {asset!r}")
    thr = run.budget_threshold(model, budget) if threshold is None else threshold
    s = run.scored
    pick = (s["asset_id"] == asset) & s["eligible"] & (s[f"score_{model}"] >= thr)
    episodes = episodes_from_alerts(
        pd.DataFrame({"asset_id": s.loc[pick, "asset_id"], "hour": s.loc[pick, "hour"]}),
        run.event_config.refractory,
    )
    fails = run.fleet.failures
    classified = classify_episodes(episodes, fails, run.event_config)
    items: list[tuple[int, int, str]] = []
    for ep in classified.itertuples(index=False):
        if ep.kind == "false":
            verdict = "false episode"
        else:
            lead = int(ep.failure_hour) - int(ep.start)
            verdict = (
                f"{ep.kind}: {lead} h ({lead / 24:.1f} d) before the failure on "
                f"{fmt_hour(ep.failure_hour)}"
            )
        period = run.split.period_of(np.array([ep.start]))[0]
        items.append(
            (
                int(ep.start),
                0,
                f"{fmt_hour(ep.start)}  alert episode to {fmt_hour(ep.end)}, "
                f"{ep.n_alerts} alerts [{period}]  {verdict}",
            )
        )
    for f in fails[fails["asset_id"] == asset].itertuples(index=False):
        items.append(
            (
                int(f.hour),
                1,
                f"{fmt_hour(f.hour)}  FAILURE {f.code}, down {int(f.downtime_hours) // 24} days",
            )
        )
    items.sort()
    head = f"Timeline for {asset}: {model} model, threshold {thr:.4f}"
    if not items:
        return head + "\n(no alert episodes and no failures)"
    return "\n".join([head, *[text for _, _, text in items]])
