"""金利差（3 か月物国債利回り − 実効 FF 金利）と点灯期間の図を作る。

    python plot_spread.py        # → docs/spread.png

米国の金利データ（data/us_rates.csv）だけを使うので、指数データがなくても動く。
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

from indicator import START, THRESHOLD, load_rates  # noqa: E402

INK, MUTED, GRID, SURFACE, SERIES = "#191919", "#666666", "#e6e6e6", "#ffffff", "#257de0"


def lit_spans(lit):
    """True が続く区間の（開始日, 終了日）を返す。"""
    spans, start, prev = [], None, None
    for day, on in lit.items():
        if on and start is None:
            start = day
        if not on and start is not None:
            spans.append((start, prev))
            start = None
        prev = day
    if start is not None:
        spans.append((start, prev))
    return spans


def main():
    rates = load_rates("data/us_rates.csv").ffill()
    spread = (rates["DGS3MO"] - rates["DFF"]).loc[START:].dropna()
    lit = spread >= THRESHOLD

    fig, ax = plt.subplots(figsize=(9.6, 4.2), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    for a, b in lit_spans(lit):
        ax.axvspan(a, b, color=SERIES, alpha=0.14, linewidth=0)
    ax.axhline(THRESHOLD, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
    ax.axhline(0, color=GRID, linewidth=1)
    ax.plot(spread.index, spread.values, color=SERIES, linewidth=1.4)

    ax.annotate(f"threshold +{THRESHOLD:.2f}", xy=(spread.index[0], THRESHOLD), xytext=(4, 5),
                textcoords="offset points", fontsize=8.5, color=MUTED)
    first_big = next((a for a, b in lit_spans(lit) if (b - a).days > 60), None)
    if first_big is not None:
        ax.annotate("shaded = lit\n(spread ≥ threshold)", xy=(first_big, spread.max() * 0.82), xytext=(-8, 0),
                    textcoords="offset points", ha="right", fontsize=8.5, color=MUTED)

    ax.set_title("US 3-month Treasury yield minus effective fed funds rate (percentage points)",
                 loc="left", fontsize=10.5, color=INK)
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#b3b3b3")
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    ax.margins(x=0.01)
    fig.tight_layout()
    out = Path("docs") / "spread.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=160, facecolor=SURFACE)
    print("saved:", out)


if __name__ == "__main__":
    main()
