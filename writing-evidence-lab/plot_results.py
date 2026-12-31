"""Render the four report figures from the CSV files written by the experiments."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.font_manager import fontManager
from matplotlib.patches import Rectangle


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "figures"
METHODS = {
    "length": "长度基线", "style": "文体回归", "bigram": "字二元组",
    "bert": "BERT 校准", "bert_default": "BERT 0.5",
}
CONDITIONS = {"original": "原文", "layout": "排版", "punctuation": "标点", "excerpt": "等长摘录"}
TEAL, ORANGE = "#086B5C", "#B94B0E"
INK, GREY, GRID = "#193339", "#4B6369", "#D8E3E3"
WIDTH, HEIGHT = 6.4, 2.56  # Inches on the report page. Drawing coordinates use points.
W, H = WIDTH * 72, HEIGHT * 72


def rows(name):
    with (ROOT / "outputs" / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def canvas():
    fig = plt.figure(figsize=(WIDTH, HEIGHT), dpi=300, facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, W), ylim=(H, 0))
    ax.set_axis_off()
    return ax


def label(ax, x, y, text, color=INK, align="center", size=9.6, bold=False):
    return ax.text(x, y, text, ha=align, va="center", color=color, fontsize=size,
                   fontweight="bold" if bold else "normal")


def line(ax, x1, y1, x2, y2, color=GRID, width=0.6):
    ax.plot([x1, x2], [y1, y2], color=color, lw=width, solid_capstyle="butt")


def rect(ax, x, y, w, h, color):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=color, edgecolor="none", zorder=2.2))


def save(ax, name):
    fig = ax.figure
    fig.savefig(OUT / name, dpi=300, facecolor="white")
    plt.close(fig)
    print(name)


def baseline(data):
    ax = canvas()
    label(ax, 4, 10, "检测方法", align="left", bold=True)
    line(ax, 4, 21, W-4, 21, "#B5CACA", 0.85)
    for i, method in enumerate(METHODS.values()):
        y = 34 + 23*i
        label(ax, 4, y, method, align="left")
        line(ax, 4, y+11.5, W-4, y+11.5, "#E8EEEE", 0.5)

    # Separate scales keep the low false positive rates and their intervals legible.
    for col, key, title, maximum, step, color in (
        (0, "recall", "召回率（%）", 100, 25, TEAL),
        (1, "fpr", "误报率（%）", 15, 5, ORANGE),
    ):
        left = 81 + 200*col
        scale = 134/maximum
        label(ax, left+87, 10, title, color, bold=True, size=10.2)
        for t in range(0, maximum+1, step):
            xx = left + t*scale
            line(ax, xx, 22, xx, 137, GRID)
            label(ax, xx, 147, str(t), GREY, size=9.1)
        for i, key_model in enumerate(METHODS):
            row = data[key_model, "original"]
            y = 34 + 23*i
            mid, lo, hi = [100*float(row[key+s]) for s in ("", "_low", "_high")]
            a, b, c = [left + x*scale for x in (lo, hi, mid)]
            line(ax, a, y, b, y, color, 1.4)
            for x in (a, b):
                line(ax, x, y-3, x, y+3, color, 1.15)
            ax.plot(c, y, marker="o", markersize=5.9, color=color, markeredgewidth=0)
            label(ax, left+172, y, f"{mid:.1f}", color, align="right", bold=True)
    label(ax, W/2, 172, "圆点表示估计值，横线表示 Wilson 95% 置信区间。两栏横轴刻度不同。", GREY, size=9.1)
    save(ax, "baseline.png")


def variants(data):
    ax = canvas()
    label(ax, 4, 34, "检测方法", align="left", bold=True)
    for i, method in enumerate(METHODS.values()):
        label(ax, 4, 58+27.5*i, method, align="left")
    for col, key, title, maximum, color in (
        (0, "recall", "召回率", 100, TEAL), (1, "fpr", "误报率", 15, ORANGE)
    ):
        left = 65+201*col
        dx = 47.6
        label(ax, left+2*dx, 10, f"{title}（0–{maximum}%）", color, size=10.2, bold=True)
        line(ax, left, 21, left+4*dx, 21, color, 0.9)
        for j, (variant, caption) in enumerate(CONDITIONS.items()):
            x = left+dx*j
            label(ax, x+dx/2, 34, caption, GREY, size=9.3)
            for i, method in enumerate(METHODS):
                v = float(data[method, variant][key])*100
                y = 58+27.5*i
                # White-to-color interpolation, with an explicit scale in each heading.
                tint = 0.035+0.30*min(1, v/maximum)
                shade = tuple(1-tint*(1-c) for c in to_rgb(color))
                rect(ax, x+0.8, y-12.8, dx-1.6, 25.6, shade)
                label(ax, x+dx/2, y, f"{v:.1f}")
    save(ax, "variants.png")


def grouped_bars(names, first, second, captions, ticks, percent, filename):
    ax = canvas()
    left, right, top, bottom = 34, W-5, 40, 156
    scale = (bottom-top)/ticks[-1]
    for t in ticks:
        y = bottom-t*scale
        label(ax, left-6, y, str(t)+("%" if percent else ""), GREY, "right", 9.1)
        line(ax, left, y, right, y, GRID if t else "#9CB3B3", 0.62 if t else 0.9)
    step = (right-left)/len(names)
    bar = min(step*0.245, 32)
    for i, name in enumerate(names):
        mid = left + step*(i+0.5)
        label(ax, mid, 172, name, size=9.5)
        for sign, series, color in ((-1, first, TEAL), (1, second, ORANGE)):
            center = mid+sign*(bar/2+2.4)
            value = series[i]
            h = value*scale
            rect(ax, center-bar/2, bottom-h, bar, h, color)
            number = f"{value:.1f}%" if percent else str(value)
            tag = label(ax, center, bottom-h-8.8, number, color, bold=True, size=9.4)
            tag.set_bbox({"facecolor": "white", "edgecolor": "none", "pad": 0.6})
    for i, (text, color) in enumerate(zip(captions, (TEAL, ORANGE))):
        x = W/2-134+138*i
        rect(ax, x, 7, 10, 8, color)
        label(ax, x+15, 11, text, align="left", size=9.5)
    save(ax, filename)


def main():
    available = {font.name for font in fontManager.ttflist}
    choices = ("Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC",
               "PingFang SC", "WenQuanYi Zen Hei", "SimHei", "SimSun", "Arial Unicode MS")
    chosen = next((f for f in choices if f in available), None)
    if not chosen:
        raise SystemExit("未找到中文字体，请先安装微软雅黑或 Noto Sans CJK SC。")
    plt.rcParams["font.family"] = chosen
    OUT.mkdir(exist_ok=True)
    data = {(r["model"], r["variant"]): r for r in rows("metrics.csv")}
    baseline(data)
    variants(data)

    edits = {r["model"]: r for r in rows("qwen_changes.csv") if r["subset"] == "all"}
    assert all(int(edits[m]["n"]) == 20 for m in METHODS)
    grouped_bars(list(METHODS.values()), *[[int(edits[m][k]) for m in METHODS] for k in ("before", "after")],
                 ("原文阳性数（共 20 篇）", "编辑后阳性数（共 20 篇）"), (0, 5, 10, 15, 20), False, "qwen.png")

    marker = {r["condition"]: r for r in rows("marker_metrics.csv")}
    names = {"original": "原文", "layout": "排版后", "excerpt": "摘录"}
    labels = [f"{name}（{marker[k]['slots']} 句）" for k, name in names.items()]
    n = int(marker["original"]["n"])
    assert all(int(marker[k]["n"]) == n for k in names)
    grouped_bars(labels, *[[float(marker[k][s])*100 for k in names] for s in ("tpr", "fpr")],
                 (f"标记组检出率（{n} 篇）", f"对照组误报率（{n} 篇）"),
                 (0, 25, 50, 75, 100), True, "marker.png")


if __name__ == "__main__":
    main()
