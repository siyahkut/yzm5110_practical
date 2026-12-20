"""Experiment reports shared by training and independent scoring."""

import csv
import json

from PIL import Image, ImageDraw, ImageFont

from ..features.cache import write_json

CURVES = (("losses", "total_loss"), ("losses", "observability_loss"), ("losses", "compliance_loss"),
          ("audit", "macro_f1"), ("observability", "f1"), ("conditional_compliance", "f1"))


def predictions(output, metrics, rows, suffix=""):
    with (output / f"predictions{suffix}.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    matrices = {k: {"labels": metrics[k]["labels"], "matrix": metrics[k]["confusion_matrix"]}
                for k in ("audit", "observability", "conditional_compliance") if metrics[k] is not None}
    write_json(output / f"confusion_matrices{suffix}.json", {"scope": metrics["scope"], **matrices})


def flatten(record, prefix=""):
    for key, value in record.items():
        if isinstance(value, dict):
            yield from flatten(value, prefix + key + ".")
        elif not isinstance(value, list):
            yield prefix + key, value


def history_files(output, history, best):
    write_json(output / "history.json", history)
    with (output / "history.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict(flatten(history[0]))))
        writer.writeheader()
        writer.writerows(dict(flatten(row)) for row in history)

    image = Image.new("RGB", (1200, 730), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=16)
    colors = {"train": "#1762ad", "val": "#be5019"}
    for i, (split, color) in enumerate(colors.items()):
        draw.text((40 + i * 100, 12), split, fill=color, font=font)
    draw.text((250, 12), f"Best epoch {best} (vertical line)   |   horizontal axis: epoch",
              fill="#385146", font=font)
    for i, (group, key) in enumerate(CURVES):
        x0, y0 = 60 + 400 * (i % 3), 95 + 335 * (i // 3)
        series = {s: [row[s][group][key] for row in history] for s in colors}
        top = max([1e-6] + [v for values in series.values() for v in values if v is not None])
        if group != "losses":
            top = 1
        draw.text((x0, y0 - 35), f"{group} / {key}", fill="black", font=font)
        draw.rectangle((x0, y0, x0 + 315, y0 + 245), outline="#cad3de")
        if all(v is None for values in series.values() for v in values):
            draw.text((x0 + 90, y0 + 110), "Unavailable", fill="black", font=font)
            continue
        for value in (0, top / 2, top):
            draw.text((x0 - 4, y0 + 245 * (1 - value / top)), f"{value:.3g}", anchor="rm", fill="black")
        def x(epoch):
            return x0 + 315 * (epoch - 1) / max(1, len(history) - 1)
        draw.line((x(best), y0, x(best), y0 + 245), fill="#578666", width=2)
        for n in {1, len(history)}:
            draw.text((x(n), y0 + 250), str(n), fill="black")
        for split, values in series.items():
            previous = None
            for epoch, value in enumerate(values, 1):
                if value is None:
                    previous = None
                    continue
                point = x(epoch), y0 + 245 * (1 - value / top)
                if previous:
                    draw.line([previous, point], fill=colors[split], width=2)
                else:
                    draw.point(point, fill=colors[split])
                previous = point
    image.save(output / "learning_curves.png")
