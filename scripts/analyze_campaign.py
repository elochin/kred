#!/usr/bin/env python3
"""Statistical analysis and figure generator for the KRED ns-3 campaign.

Works with pure Python stdlib; uses matplotlib (and scipy if installed) when available,
and falls back to gnuplot for plots when matplotlib is absent.
"""

from __future__ import annotations

import argparse
import csv
import math
import shutil
import statistics
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

METRICS = [
    ("q_mean", "Mean Queue Length (pkts)"),
    ("q_std", "Queue Length Std Dev (pkts)"),
    ("q_cv", "Queue Length CV"),
    ("q_oor_pct", "Out of Range (%)"),
    ("delay_mean_ms", "Mean Queue Delay (ms)"),
    ("drop_pct", "TCP Drop Rate (%)"),
    ("link_mbps", "Link Utilization (Mbps)"),
    ("goodput_mbps", "Aggregate Goodput (Mbps)"),
    ("jain", "Jain Fairness Index"),
]

# Two-sided 95% Student-t critical values (alpha = 0.05) for df = 1..30
T_CRIT_95 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
    6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
    11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
    16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
    21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060,
    26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042,
}


def t_crit_95(df: float) -> float:
    idf = int(round(df))
    if idf <= 0:
        return 1.96
    if idf in T_CRIT_95:
        return T_CRIT_95[idf]
    return 1.96


def ci95(vals: List[float]) -> Tuple[float, float, float]:
    if not vals:
        return 0.0, 0.0, 0.0
    mean = statistics.mean(vals)
    if len(vals) < 2:
        return mean, 0.0, 0.0
    sd = statistics.stdev(vals)
    half = t_crit_95(len(vals) - 1) * sd / math.sqrt(len(vals))
    return mean, sd, half


def erfc_p_two_sided(z: float) -> float:
    return math.erfc(abs(z) / math.sqrt(2.0))


def welch_test(a: List[float], b: List[float]) -> Tuple[float, float]:
    if len(a) < 2 or len(b) < 2:
        return 0.0, 1.0
    try:
        from scipy import stats  # type: ignore

        res = stats.ttest_ind(a, b, equal_var=False)
        return float(res.statistic), float(res.pvalue)
    except Exception:
        ma, mb = statistics.mean(a), statistics.mean(b)
        va, vb = statistics.variance(a), statistics.variance(b)
        se2 = va / len(a) + vb / len(b)
        if se2 <= 0.0:
            return 0.0, 1.0 if math.isclose(ma, mb) else 0.0
        t_stat = (ma - mb) / math.sqrt(se2)
        p_approx = erfc_p_two_sided(t_stat)
        return t_stat, p_approx


def mann_whitney_u(a: List[float], b: List[float]) -> Tuple[float, float]:
    if not a or not b:
        return 0.0, 1.0
    try:
        from scipy import stats  # type: ignore

        res = stats.mannwhitneyu(a, b, alternative="two-sided")
        return float(res.statistic), float(res.pvalue)
    except Exception:
        n1, n2 = len(a), len(b)
        combined = [(v, 0) for v in a] + [(v, 1) for v in b]
        combined.sort(key=lambda x: x[0])
        rank_sum_a = 0.0
        i = 0
        while i < len(combined):
            j = i
            while j < len(combined) and combined[j][0] == combined[i][0]:
                j += 1
            avg_rank = 0.5 * (i + 1 + j)
            for k in range(i, j):
                if combined[k][1] == 0:
                    rank_sum_a += avg_rank
            i = j
        u1 = rank_sum_a - n1 * (n1 + 1) / 2.0
        mu = n1 * n2 / 2.0
        sd = math.sqrt(n1 * n2 * (n1 + n2 + 1) / 12.0)
        if sd <= 0.0:
            return u1, 1.0
        z = (u1 - mu) / sd
        return u1, erfc_p_two_sided(z)


def load_rows(summary_csv: Path) -> List[Dict[str, str]]:
    with summary_csv.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def delay_sort_key(d: str) -> float:
    return float(d.replace("ms", "").strip()) if d.endswith("ms") else 0.0


def generate_summary_and_tests(
    rows: List[Dict[str, str]],
    results_dir: Path,
) -> Dict[Tuple[str, str, str, str], Dict[str, Tuple[float, float, float]]]:
    grouped: Dict[Tuple[str, str, str, str], List[Dict[str, str]]] = defaultdict(list)
    for r in rows:
        key = (r["stage"], r["group"], r["aqm"], r["delay"])
        grouped[key].append(r)

    stats_table: Dict[Tuple[str, str, str, str], Dict[str, Tuple[float, float, float]]] = {}
    out_csv = results_dir / "summary_stats.csv"
    header = ["stage", "group", "aqm", "delay", "n"]
    for m, _ in METRICS:
        header.extend([f"{m}_mean", f"{m}_std", f"{m}_ci95"])

    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for key in sorted(grouped.keys(), key=lambda k: (k[0], k[1], delay_sort_key(k[3]), k[2])):
            grows = grouped[key]
            row_out = list(key) + [len(grows)]
            mstats: Dict[str, Tuple[float, float, float]] = {}
            for m, _ in METRICS:
                vals = [float(x[m]) for x in grows if x.get(m, "") != ""]
                mean, sd, half = ci95(vals)
                mstats[m] = (mean, sd, half)
                row_out.extend([f"{mean:.6f}", f"{sd:.6f}", f"{half:.6f}"])
            stats_table[key] = mstats
            writer.writerow(row_out)

    # Welch + Mann-Whitney tests: kred vs others on main comparisons
    md_lines = [
        "# Statistical Tests (Fixed KRED vs. Other AQMs)",
        "",
        "> Note: Without `scipy`, Welch p-values use the asymptotic normal approximation.",
        "",
        "| Stage | Delay | Comparison | Metric | Mean A | Mean B | Welch t (p) | Mann-Whitney U (p) |",
        "|---|---|---|---|---:|---:|---:|---:|",
    ]
    key_metrics = ["q_mean", "q_cv", "q_oor_pct", "delay_mean_ms", "drop_pct", "jain"]
    for stage, delay in [("B_grad", "30ms"), ("C_step", "30ms"), ("D_rttvar", "50ms")]:
        ref_key = (stage, "main", "kred", delay)
        if ref_key not in grouped:
            continue
        for other in ["kred-legacy", "red", "ared", "droptail"]:
            oth_key = (stage, "main", other, delay)
            if oth_key not in grouped:
                continue
            for m in key_metrics:
                va = [float(x[m]) for x in grouped[ref_key]]
                vb = [float(x[m]) for x in grouped[oth_key]]
                wt, wp = welch_test(va, vb)
                mu, mp = mann_whitney_u(va, vb)
                md_lines.append(
                    f"| `{stage}` | `{delay}` | `kred` vs `{other}` | `{m}` | "
                    f"{statistics.mean(va):.3f} | {statistics.mean(vb):.3f} | "
                    f"{wt:.2f} ({wp:.3g}) | {mu:.1f} ({mp:.3g}) |"
                )

    (results_dir / "statistical_tests.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return stats_table


def generate_plots_matplotlib(
    stats_table: Dict[Tuple[str, str, str, str], Dict[str, Tuple[float, float, float]]],
    traces_dir: Path,
    fig_dir: Path,
) -> None:
    import matplotlib  # type: ignore

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # type: ignore

    fig_dir.mkdir(parents=True, exist_ok=True)
    aqm_order = ["kred", "kred-legacy", "ared", "red", "droptail"]
    aqm_labels = {
        "kred": "KRED (fixed)",
        "kred-legacy": "KRED (legacy)",
        "ared": "ARED",
        "red": "RED",
        "droptail": "DropTail",
    }

    # 1. Queue time-series panels (matching Figs 5, 7, 9)
    for stage, delay, out_name in [
        ("B_grad", "30ms", "fig_grad_d30ms_aqms"),
        ("C_step", "30ms", "fig_step_d30ms_aqms"),
        ("D_rttvar", "50ms", "fig_rttvar_d50ms_aqms"),
    ]:
        present = []
        for aqm in aqm_order:
            matches = sorted(traces_dir.glob(f"{stage}_main_{aqm}_*_{delay}_r1.csv"))
            if matches:
                present.append((aqm, matches[0]))
        if not present:
            continue
        fig, axes = plt.subplots(len(present), 1, figsize=(10, 2.4 * len(present)), sharex=True)
        if len(present) == 1:
            axes = [axes]
        for ax, (aqm, path) in zip(axes, present):
            t, cur_q, avg_q = [], [], []
            with path.open("r", encoding="utf-8") as f:
                rd = csv.DictReader(f)
                for row in rd:
                    ts = row.get("time_s")
                    cq = row.get("cur_q_pkts")
                    aq = row.get("avg_q_pkts")
                    if ts is None or cq is None or aq is None:
                        continue
                    try:
                        t.append(float(ts))
                        cur_q.append(float(cq))
                        avg_q.append(float(aq))
                    except ValueError:
                        continue
            ax.plot(t, cur_q, lw=0.7, alpha=0.85, label="Instantaneous queue")
            if any(v > 0.0 for v in avg_q):
                ax.plot(t, avg_q, lw=1.4, label="EWMA average")
            min_th = 100 if aqm.startswith("kred") else 50
            if aqm != "droptail":
                ax.axhline(min_th, ls="--", lw=0.8, color="gray")
                ax.axhline(150, ls="--", lw=0.8, color="gray")
            ax.set_ylim(0, 210)
            ax.set_ylabel("pkts")
            ax.set_title(f"{aqm_labels.get(aqm, aqm)} ({stage}, delay={delay})")
            ax.grid(True, alpha=0.3)
            ax.legend(loc="upper right", fontsize=8)
        axes[-1].set_xlabel("Time (s)")
        fig.tight_layout()
        fig.savefig(fig_dir / f"{out_name}.png", dpi=200)
        fig.savefig(fig_dir / f"{out_name}.pdf")
        plt.close(fig)

    # 2. RTT sweep comparison (kred vs kred-legacy vs ared)
    for stage, title_tag in [("B_grad", "Scenario 1 (grad)"), ("C_step", "Scenario 2 (step)"), ("D_rttvar", "Scenario 2 (RTT var)")]:
        delays = sorted({k[3] for k in stats_table if k[0] == stage and k[1] == "main"}, key=delay_sort_key)
        if not delays:
            continue
        xvals = [2.0 * delay_sort_key(d) + 4.0 for d in delays]
        for metric, ylabel in [("q_cv", "Queue CV"), ("q_oor_pct", "Out of Range (%)"), ("delay_mean_ms", "Mean Delay (ms)"), ("drop_pct", "Drop Rate (%)")]:
            fig, ax = plt.subplots(figsize=(7.5, 4.5))
            for aqm in ["kred", "kred-legacy", "ared"]:
                ys, es = [], []
                xs = []
                for x, d in zip(xvals, delays):
                    k = (stage, "main", aqm, d)
                    if k in stats_table:
                        m, _, ci = stats_table[k][metric]
                        xs.append(x)
                        ys.append(m)
                        es.append(ci)
                if xs:
                    ax.errorbar(xs, ys, yerr=es, marker="o", capsize=4, label=aqm_labels.get(aqm, aqm))
            ax.set_xlabel("Nominal RTT (ms)")
            ax.set_ylabel(ylabel)
            ax.set_title(f"{title_tag}: {ylabel} vs RTT (95% CI)")
            ax.grid(True, alpha=0.3)
            ax.legend()
            fig.tight_layout()
            fig.savefig(fig_dir / f"fig_{stage}_{metric}_vs_rtt.png", dpi=200)
            fig.savefig(fig_dir / f"fig_{stage}_{metric}_vs_rtt.pdf")
            plt.close(fig)

    # 3. Sensitivity bar chart (Stage E vs baseline C_step/main/kred/30ms)
    sens_groups = [("main_25x25", ("C_step", "main", "kred", "30ms"))]
    for k in sorted(stats_table):
        if k[0] == "E_sens":
            sens_groups.append((k[1], k))
    if len(sens_groups) > 1:
        fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
        labels = [g[0] for g in sens_groups]
        for ax, (metric, ylabel) in zip(
            axes, [("q_mean", "Mean Queue (pkts)"), ("q_cv", "Queue CV"), ("drop_pct", "Drop Rate (%)")]
        ):
            means = [stats_table[g[1]][metric][0] if g[1] in stats_table else 0.0 for g in sens_groups]
            errs = [stats_table[g[1]][metric][2] if g[1] in stats_table else 0.0 for g in sens_groups]
            ax.bar(range(len(labels)), means, yerr=errs, capsize=3)
            ax.set_xticks(range(len(labels)))
            ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
            ax.set_ylabel(ylabel)
            ax.grid(True, axis="y", alpha=0.3)
        fig.suptitle("KRED Sensitivity Analysis (Scenario 2, delay=30ms, 95% CI)")
        fig.tight_layout()
        fig.savefig(fig_dir / "fig_sensitivity.png", dpi=200)
        fig.savefig(fig_dir / "fig_sensitivity.pdf")
        plt.close(fig)


def generate_plots_gnuplot(traces_dir: Path, fig_dir: Path) -> None:
    if shutil.which("gnuplot") is None:
        return
    # Detect pngcairo vs png fallback (headless servers often lack pngcairo)
    terms_proc = subprocess.run(["gnuplot", "-e", "set terminal"], capture_output=True, text=True)
    terms = terms_proc.stdout + terms_proc.stderr
    term = "pngcairo size 900,320" if "pngcairo" in terms else "png size 900,320"
    fig_dir.mkdir(parents=True, exist_ok=True)
    for trace in sorted(traces_dir.glob("*_r1.csv")):
        out_png = fig_dir / f"{trace.stem}.png"
        gp = (
            f"set terminal {term}\n"
            f"set output '{out_png}'\n"
            f"set datafile separator ','\n"
            f"set xlabel 'Time (s)'\n"
            f"set ylabel 'Queue (pkts)'\n"
            f"set yrange [0:210]\n"
            f"set grid\n"
            f"plot '{trace}' using 1:2 with lines title 'cur_q', "
            f"'{trace}' using 1:3 with lines lw 2 title 'avg_q'\n"
        )
        subprocess.run(["gnuplot", "-e", gp], check=False)


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze KRED campaign results and generate figures.")
    parser.add_argument("--out-dir", required=True, type=Path, help="Campaign output directory")
    parser.add_argument("--skip-plots", action="store_true", help="Only compute CSV/Markdown statistics")
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    results_dir = out_dir / "results"
    summary_csv = results_dir / "campaign_summary.csv"
    if not summary_csv.is_file():
        print(f"ERROR: missing {summary_csv}", flush=True)
        return 1

    rows = load_rows(summary_csv)
    stats_table = generate_summary_and_tests(rows, results_dir)
    print(f"Wrote {results_dir / 'summary_stats.csv'} and {results_dir / 'statistical_tests.md'} ({len(rows)} rows)")

    if not args.skip_plots:
        fig_dir = out_dir / "figures"
        traces_dir = results_dir / "traces"
        try:
            import matplotlib  # noqa: F401

            generate_plots_matplotlib(stats_table, traces_dir, fig_dir)
            print(f"Generated matplotlib figures in {fig_dir}")
        except Exception as exc:
            print(f"matplotlib unavailable ({exc}); falling back to gnuplot")
            generate_plots_gnuplot(traces_dir, fig_dir)
            print(f"Generated gnuplot figures in {fig_dir}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
