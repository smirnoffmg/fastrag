"""Charts for the defence slides, drawn from the evaluation reports.

Usage: uv run --with matplotlib python -I charts.py <reports dir> <out dir>
Blue marks the final system, grey the baseline and context, orange the one
point a slide is about. Every chart is a vector PDF in the slide font.
"""

import json
import re
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

BLUE, GREY, ORANGE, INK, MUTED = "#123194", "#9AA0AA", "#E08A2C", "#222222", "#6E6E6E"
FONT_DIR = Path("/usr/local/texlive/2026/texmf-dist/fonts/opentype/public/montserrat")


def setup() -> None:
    for style in ("Regular", "SemiBold"):
        font_manager.fontManager.addfont(str(FONT_DIR / f"Montserrat-{style}.otf"))
    plt.rcParams.update(
        {
            "font.family": "Montserrat",
            "font.size": 16,
            "axes.edgecolor": MUTED,
            "axes.labelcolor": INK,
            "xtick.color": MUTED,
            "ytick.color": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 3,
        }
    )


def comma(x: float, digits: int = 2) -> str:
    return f"{x:.{digits}f}".replace(".", ",")


def dot_rows(ax, rows, series, xlim) -> None:
    """Cleveland dot plot: one row per metric, one dot per system, value labels."""
    for i, (label, _) in enumerate(rows):
        ax.axhline(i, color="#E6E8EC", lw=1, zorder=0)
    for name, color, key_of in series:
        xs = [key_of(key) for _, key in rows]
        ax.scatter(xs, range(len(rows)), s=200, color=color, zorder=3, edgecolor="white", lw=2)
    ax.set_yticks(range(len(rows)), [label for label, _ in rows])
    ax.set_xlim(*xlim)
    ax.set_ylim(len(rows) - 0.4, -0.6)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.xaxis.set_major_formatter(lambda v, _: comma(v, 2))


def dot_legend(fig, items) -> None:
    handles = [Line2D([], [], marker="o", ls="", markersize=12, color=c, label=t) for t, c in items]
    fig.legend(handles=handles, loc="upper right", ncol=len(items), frameon=False, fontsize=15)


def retrieval_chart(reports: Path, out: Path) -> None:
    data = json.loads((reports / "retrieval.json").read_text(encoding="utf-8"))
    base, final = data["bm25 (baseline)"], data["hybrid + rerank"]
    rows = [
        ("Нужный документ среди первых пяти", "hit@5"),
        ("Сколько нужных документов найдено", "recall@5"),
        ("Нужный документ на первом месте", "mrr"),
        ("Нужные документы выше лишних", "ndcg@5"),
    ]
    fig, ax = plt.subplots(figsize=(9, 4.4))
    dot_rows(ax, rows, [("BM25", GREY, base.get), ("гибрид", BLUE, final.get)], (0.88, 1.012))
    ax.set_xticks([0.88, 0.92, 0.96, 1.0], ["0,88", "0,92", "0,96", "1,00"])
    for i, (_, key) in enumerate(rows):
        ax.annotate(comma(base[key]), (base[key], i), xytext=(0, -20), textcoords="offset points",
                    ha="center", color=MUTED, fontsize=14)
        ax.annotate(comma(final[key]), (final[key], i), xytext=(0, -20),
                    textcoords="offset points", ha="center", color=INK, fontsize=14,
                    fontweight="semibold")
    dot_legend(fig, [("Baseline", GREY), ("Итоговая система", BLUE)])
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(out / "chart-retrieval.pdf")


def answers_chart(reports: Path, out: Path) -> None:
    data = json.loads((reports / "answers.json").read_text(encoding="utf-8"))
    base, final = data["baseline"], data["final"]
    higher = [
        ("Верные ответы", "judge_correct"),
        ("Ссылка подтверждает сказанное", "citation_precision"),
        ("Отказ, когда ответа в документах нет", "refusal_recall"),
    ]
    lower = [
        ("Факты, которых нет в источнике", "unsupported_share"),
        ("Отказ, хотя ответ в документах есть", "false_refusal_rate"),
        ("Ответ, хотя ответа в документах нет", "answered_unanswerable_rate"),
    ]
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(11, 5.4))
    for ax, rows, xlim, title in (
        (top, higher, (0.7, 1.06), "Чем больше, тем лучше"),
        (bottom, lower, (-0.02, 0.31), "Чем меньше, тем лучше"),
    ):
        dot_rows(ax, rows, [("baseline", GREY, base.get), ("final", BLUE, final.get)], xlim)
        ax.set_title(title, loc="left", fontsize=15, color=MUTED, pad=4)
        for i, (_, key) in enumerate(rows):
            b, f = base[key], final[key]
            same = abs(b - f) < 1e-9
            ax.annotate(comma(f), (f, i), xytext=(12, -5), textcoords="offset points",
                        fontsize=14, fontweight="semibold", color=INK)
            ax.annotate(comma(b) if not same else "у обеих", (b, i),
                        xytext=(-12, -5) if not same else (52, -5), textcoords="offset points",
                        ha="right" if not same else "left", fontsize=14, color=MUTED)
    dot_legend(fig, [("Baseline", GREY), ("Итоговая система", BLUE)])
    fig.tight_layout(rect=(0, 0, 1, 0.93), h_pad=1.5)
    fig.savefig(out / "chart-answers.pdf")


def gate_chart(reports: Path, out: Path) -> None:
    text = (reports / "gate.md").read_text(encoding="utf-8")
    threshold = float(re.search(r"Выбранный порог: `(-?[\d.]+)`", text).group(1))
    rows = re.findall(r"^\| (QA-\d+)\s*\| (\w+)\s*\| \d\s*\| (\w+)\s*\| (-?[\d.]+)", text, re.M)
    assert len(rows) >= 10, "gate.md: per-question table not found"
    fig, ax = plt.subplots(figsize=(9, 3.9))
    ax.axvline(threshold, color=INK, lw=2, ls=(0, (4, 3)))
    ax.text(threshold + 0.2, 1.55, "порог отказа", ha="left", fontsize=15, color=INK)
    for qid, _category, expected, score in rows:
        s = float(score)
        has_answer = expected == "answered"
        y = 1.0 if has_answer else 0.0
        wrong = has_answer and s < threshold
        color = ORANGE if wrong else (BLUE if has_answer else GREY)
        ax.scatter(s, y, s=220, color=color, edgecolor="white", lw=2, zorder=3)
        if wrong:
            ax.annotate(f"{qid}, ответ есть,\nно система отказала", (s, y), xytext=(12, -14),
                        textcoords="offset points", ha="right", va="top", fontsize=14, color=INK)
    ax.set_yticks([0, 1], ["Ответа\nв документах нет", "Ответ\nв документах есть"])
    ax.set_ylim(-0.5, 1.8)
    ax.set_xlabel("Насколько лучший фрагмент подходит к вопросу")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.xaxis.set_major_formatter(lambda v, _: comma(v, 0))
    fig.tight_layout()
    fig.savefig(out / "chart-gate.pdf")


def errors_chart(reports: Path, out: Path) -> None:
    names = {
        "unsupported_claims": "Факт, которого нет в источнике",
        "uncited_claims": "Факт без ссылки",
        "false_refusal": "Отказ, хотя ответ есть",
        "incorrect": "Неверный ответ",
        "answered_unanswerable": "Ответ, хотя ответа нет",
    }
    counts = {"baseline": Counter(), "final": Counter()}
    for line in (reports / "errors.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            e = json.loads(line)
            if e["system"] in counts:
                counts[e["system"]].update(e["errors"])
    keys = [k for k in names if counts["baseline"][k] or counts["final"][k]]
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    h = 0.36
    for j, (system, color) in enumerate((("baseline", GREY), ("final", BLUE))):
        vals = [counts[system][k] for k in keys]
        ys = [i + (j - 0.5) * (h + 0.04) for i in range(len(keys))]
        ax.barh(ys, vals, height=h, color=color)
        for y, v in zip(ys, vals):
            ax.text(v + 0.15, y, str(v), va="center", fontsize=14,
                    color=INK if system == "final" else MUTED)
    ax.set_yticks(range(len(keys)), [names[k] for k in keys])
    ax.invert_yaxis()
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.set_xticks([])
    ax.tick_params(axis="y", length=0)
    ax.legend(handles=[Patch(color=GREY, label="Baseline"), Patch(color=BLUE, label="Итоговая система")],
              loc="lower right", bbox_to_anchor=(1, 1.0), ncol=2, frameon=False, fontsize=14, handlelength=1)
    fig.tight_layout()
    fig.savefig(out / "chart-errors.pdf")


def tradeoff_chart(reports: Path, out: Path) -> None:
    data = json.loads((reports / "compare.json").read_text(encoding="utf-8"))
    labels = {  # label and its offset in points, placed by hand so they do not collide
        "BM25": ("BM25", (0, 12)),
        "hybrid (RRF) · bge-m3": ("без реранкера", (0, -34)),
        "hybrid + mmarco-mMiniLMv2-L12-H384-v1 · bge-m3": ("mMiniLM", (-30, 10)),
        "hybrid + bge-reranker-base · bge-m3": ("bge-reranker-base", (34, 10)),
        "hybrid + gte-multilingual-reranker-base · bge-m3": ("gte-multilingual", (0, 12)),
        "hybrid + bge-reranker-v2-m3 · bge-m3": ("bge-reranker-v2-m3", (0, 12)),
    }
    chosen = "hybrid + bge-reranker-v2-m3 · bge-m3"
    fig, ax = plt.subplots(figsize=(9, 4.4))
    for key, (label, offset) in labels.items():
        x, y = data[key]["latency_ms"] / 1000, data[key]["mrr"]
        when = f"{x * 1000:.0f} мс" if x < 0.1 else f"{comma(x, 1)} с"
        main = key == chosen
        ax.scatter(x, y, s=190 if main else 130, color=BLUE if main else GREY,
                   edgecolor="white", lw=2, zorder=3)
        ax.annotate(f"{label}\n{when}", (x, y), xytext=offset,
                    textcoords="offset points", ha="center", va="bottom", fontsize=14,
                    color=INK if main else MUTED, fontweight="semibold" if main else "normal")
    ax.set_xscale("log")
    ax.set_xlim(0.0012, 40)
    ax.set_ylim(0.85, 1.05)
    ax.set_xticks([0.001, 0.01, 0.1, 1, 10], ["0,001", "0,01", "0,1", "1", "10"])
    ax.set_xlabel("Время поиска на один вопрос, секунды")
    ax.set_ylabel("Нужный документ\nна первом месте")
    ax.set_yticks([0.88, 0.92, 0.96, 1.0], ["0,88", "0,92", "0,96", "1,00"])
    fig.tight_layout()
    fig.savefig(out / "chart-tradeoff.pdf")


def main() -> None:
    reports, out = Path(sys.argv[1]), Path(sys.argv[2])
    setup()
    for chart in (retrieval_chart, answers_chart, gate_chart, errors_chart, tradeoff_chart):
        chart(reports, out)


if __name__ == "__main__":
    main()
