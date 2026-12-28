"""Rebuild the six portfolio SVGs from historical aggregates, with no ML dependencies."""

import json
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "figures"
INK = "#172b4d"
MUTED = "#4d627b"
TEAL = "#087f8c"
BLUE = "#2855a6"
ORANGE = "#b76624"
GRID = "#d8e2eb"
PALE = "#edf5f6"
TRACK = "#e9eff4"


class Chart:
    def __init__(self, height: int, title: str, description: str):
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="960" height="{height}" '
            f'viewBox="0 0 960 {height}" role="img" aria-labelledby="title desc">',
            f'<title id="title">{escape(title)}</title><desc id="desc">{escape(description)}</desc>',
            f'<rect width="959" height="{height-1}" x="0.5" y="0.5" fill="#ffffff" rx="12" stroke="{GRID}"/>',
            '<g font-family="Arial, Helvetica, sans-serif">',
        ]

    def text(self, x, y, value, size=15, color=INK, bold=False, anchor="start"):
        weight = "700" if bold else "400"
        self.parts.append(
            f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" fill="{color}" '
            f'font-weight="{weight}" text-anchor="{anchor}">{escape(str(value))}</text>'
        )

    def rect(self, x, y, width, height, color, radius=4, stroke="none"):
        self.parts.append(
            f'<rect x="{x:.2f}" y="{y:.2f}" width="{width:.2f}" height="{height:.2f}" '
            f'rx="{radius}" fill="{color}" stroke="{stroke}"/>'
        )

    def line(self, x1, y1, x2, y2, color=GRID, width=1, dash=""):
        dashed = f' stroke-dasharray="{dash}"' if dash else ""
        self.parts.append(
            f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
            f'stroke="{color}" stroke-width="{width}"{dashed}/>'
        )

    def dot(self, x, y, color, radius=4):
        self.parts.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{radius}" fill="{color}"/>')

    def polyline(self, points, color):
        coords = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
        self.parts.append(
            f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2.5" '
            'stroke-linejoin="round" stroke-linecap="round"/>'
        )

    def arrow(self, x1, y, x2):
        self.line(x1, y, x2, y, MUTED, 1.8)
        self.line(x2 - 5, y - 4, x2, y, MUTED, 1.8)
        self.line(x2 - 5, y + 4, x2, y, MUTED, 1.8)

    def header(self, title, subtitle):
        self.text(34, 44, title, 27, bold=True)
        self.text(34, 70, subtitle, 15, MUTED)

    def note(self, y, value):
        self.rect(34, y, 892, 36, PALE, 6)
        self.text(48, y + 23, value, 14, INK, bold=True)

    def save(self, name):
        (FIGURES / name).write_text("\n".join(self.parts + ["</g></svg>"]) + "\n", encoding="utf-8")


def pct(value):
    return f"{value * 100:.2f}%"


def comparison(results, ids, title, subtitle, filename, note, chosen_id):
    models = {model["id"]: model for model in results["models"]}
    rows = [models[model_id] for model_id in ids]
    plot = Chart(166 + len(rows) * 55 + 66, title, "Minimum validation loss, associated accuracy and parameter count for each recorded configuration.")
    plot.header(title, subtitle)
    loss_x, loss_w = 260, 275
    acc_x, acc_w = 633, 158
    plot.text(34, 108, "Configuration", 15, bold=True)
    plot.text(loss_x, 108, "Validation loss ↓", 15, bold=True)
    plot.text(acc_x, 108, "Accuracy ↑", 15, bold=True)
    plot.text(926, 108, "Parameters", 15, bold=True, anchor="end")
    bottom = 143 + len(rows) * 55
    for value in (0, .05, .10, .15, .20, .25):
        x = loss_x + loss_w * value / .25
        plot.line(x, 144, x, bottom)
        plot.text(x, 135, f"{value:.2f}", 11, MUTED, anchor="middle")
    for value in (0, .5, 1):
        x = acc_x + acc_w * value
        plot.line(x, 144, x, bottom)
        plot.text(x, 135, f"{value:.0%}", 11, MUTED, anchor="middle")
    for index, model in enumerate(rows):
        y = 154 + index * 55
        chosen = model["id"] == chosen_id
        color = TEAL if chosen else BLUE
        if chosen:
            plot.rect(25, y - 7, 910, 48, PALE, 5)
        label = f'{model["first_kernel_size"]} × {model["first_kernel_size"]}' if filename == "kernel-comparison.svg" else model["label"]
        loss = model["best_validation_loss"]
        accuracy = model["validation_accuracy_at_best_loss"]
        plot.text(34, y + 11, label, 15, INK, bold=chosen)
        plot.text(34, y + 30, f'Epoch {model["best_epoch"]}' + (" · selected" if chosen else ""), 12, TEAL if chosen else MUTED)
        plot.rect(loss_x, y + 5, loss_w, 15, TRACK)
        plot.rect(loss_x, y + 5, loss_w * loss / .25, 15, color)
        plot.text(loss_x + loss_w + 12, y + 17, f"{loss:.4f}", 14, color, bold=chosen)
        plot.rect(acc_x, y + 5, acc_w, 15, TRACK)
        plot.rect(acc_x, y + 5, acc_w * accuracy, 15, color)
        plot.text(acc_x + acc_w + 8, y + 17, f"{accuracy:.0%}", 13, color, bold=chosen)
        plot.text(926, y + 17, f'{model["trainable_parameters"]:,}', 14, INK, bold=chosen, anchor="end")
    plot.note(bottom + 20, note)
    plot.save(filename)


def model_architecture(results):
    model = next(m for m in results["models"] if m["id"] == results["selected_model"])
    rows = [
        ("RGB input", ["200 × 200 × 3", "Float32 · /255"], BLUE),
        ("Convolution 1", [f'{model["first_filters"]} filters · {model["first_kernel_size"]} × {model["first_kernel_size"]}', "ReLU · same", "Pool 2 × 2", "100 × 100 × 32"], TEAL),
        ("Convolution 2", ["32 filters · 3 × 3", "ReLU · same", "Pool 4 × 4", "25 × 25 × 32"], BLUE),
        ("Flatten", ["20,000 features"], BLUE),
        ("Dense", [f'{model["dense_units"]} units', "ReLU"], BLUE),
        ("Output", ["2 units", "Softmax"], TEAL),
    ]
    plot = Chart(348, "Selected CNN architecture", "Sequential CNN: 200 by 200 RGB images, two convolution and pooling blocks, flatten, sixteen-unit dense layer, and two softmax outputs.")
    plot.header("Selected CNN architecture", f'{model["trainable_parameters"]:,} trainable parameters · {model["first_kernel_size"]} × {model["first_kernel_size"]} first kernel · epoch {model["best_epoch"]} checkpoint')
    width, step, left, y = 136, 151, 34, 111
    for index, (title, lines, color) in enumerate(rows):
        x = left + index * step
        plot.rect(x, y, width, 132, "#f6f9fc", 8, GRID)
        plot.rect(x, y, width, 7, color, 3)
        plot.text(x + width / 2, y + 32, title, 15, color, True, "middle")
        for i, line in enumerate(lines):
            plot.text(x + width / 2, y + 55 + 19 * i, line, 12, INK, False, "middle")
        if index < len(rows) - 1:
            plot.arrow(x + width + 2, y + 66, x + step - 2)
    plot.text(34, 268, "Feature extraction", 14, MUTED, True)
    plot.line(35, 279, 473, 279, GRID, 1.5)
    plot.text(487, 268, "Classification", 14, MUTED, True)
    plot.line(488, 279, 926, 279, GRID, 1.5)
    plot.note(295, "Adam · categorical cross-entropy · 10 training epochs · select minimum validation loss")
    plot.save("model-architecture.svg")


def learning_curves(results):
    model = next(m for m in results["models"] if m["id"] == results["selected_model"])
    history, best = model["history"], model["best_epoch"]
    plot = Chart(455, "Selected model learning curves", "Train and validation loss and accuracy over all ten epochs. The selected minimum-loss checkpoint is at epoch eight.")
    plot.header("Selected model learning curves", "Recorded 5 × 5 first-kernel run · 10 epochs · no new training")
    plot.line(697, 43, 721, 43, BLUE, 3)
    plot.text(729, 48, "Training", 13)
    plot.line(810, 43, 834, 43, ORANGE, 3)
    plot.text(842, 48, "Validation", 13)
    panels = [(70, "Categorical cross-entropy", "loss", "val_loss", 0, .8, .2), (530, "Accuracy", "accuracy", "val_accuracy", 0, 1, .25)]
    for left, label, train_key, val_key, lower, upper, tick_step in panels:
        top, width, height = 130, 365, 233
        plot.text(left, 109, label, 16, bold=True)
        def x_pos(epoch):
            return left + (epoch - 1) * width / (len(history["epoch"]) - 1)
        def y_pos(value):
            return top + (upper - value) * height / (upper - lower)
        assert all(lower <= value <= upper for key in (train_key, val_key) for value in history[key])
        for i in range(round((upper - lower) / tick_step) + 1):
            v = lower + i * tick_step
            y = y_pos(v)
            plot.line(left, y, left + width, y)
            plot.text(left - 8, y + 4, f"{v:.0%}" if train_key == "accuracy" else f"{v:.1f}", 11, MUTED, anchor="end")
        for epoch in history["epoch"]:
            x = x_pos(epoch)
            plot.line(x, top, x, top + height)
            plot.text(x, top + height + 20, epoch, 11, MUTED, anchor="middle")
        for key, color in [(train_key, BLUE), (val_key, ORANGE)]:
            plot.polyline([(x_pos(epoch), y_pos(value)) for epoch, value in zip(history["epoch"], history[key])], color)
            for epoch, value in zip(history["epoch"], history[key]):
                plot.dot(x_pos(epoch), y_pos(value), color, 3)
        x = x_pos(best)
        plot.line(x, top, x, top + height, TEAL, 1.8, "5 4")
        plot.dot(x, y_pos(history[val_key][best - 1]), TEAL, 5)
        plot.text(x - 5, top - 7, f"Epoch {best}", 12, TEAL, True, "end")
        plot.text(left + width / 2, 403, "Epoch", 13, MUTED, anchor="middle")
    plot.note(413, f'Checkpoint: epoch {best}, validation loss {model["best_validation_loss"]:.4f}, validation accuracy {model["validation_accuracy_at_best_loss"]:.0%}.')
    plot.save("learning-curves.svg")


def class_performance(results):
    evaluations = results["evaluation"]
    pools = [("held_out", "Held-out evaluation"), ("unseen_saliency", "Saliency-analysis pool"), ("azure", "Azure inference")]
    plot = Chart(403, "Accuracy by recorded label", "Class-specific recall and overall accuracy across the three disjoint evaluation pools, with counts and zero-based bars.")
    plot.header("Accuracy by recorded label", "Separate evaluation pools · denominators shown · dataset labels, not gender identity")
    for i, (key, label) in enumerate(pools):
        p = evaluations[key]
        x = 34 + i * 307
        plot.text(x, 113, label, 17, bold=True)
        plot.text(x, 135, f'{p["correct"]}/{p["images"]} overall · {pct(p["accuracy"])}', 13, MUTED)
        for j, (cls, name, color) in enumerate([("male_label", "Male label", BLUE), ("female_label", "Female label", TEAL)]):
            c = p["per_class"][cls]
            y = 169 + j * 69
            plot.text(x, y, name, 14, bold=True)
            plot.text(x + 276, y, f'{c["correct"]}/{c["images"]} · {pct(c["accuracy"])}', 13, color, True, "end")
            plot.rect(x, y + 11, 276, 16, TRACK)
            plot.rect(x, y + 11, 276 * c["accuracy"], 16, color)
        for tick in (0, .5, 1):
            plot.text(x + 276 * tick, 285, f"{tick:.0%}", 12, MUTED, anchor="middle")
        plot.line(x, 268, x + 276, 268)
        plot.text(x, 318, f'{p["images"]} total images', 13, MUTED)
    held = evaluations["held_out"]["per_class"]
    gap = (held["female_label"]["accuracy"] - held["male_label"]["accuracy"]) * 100
    plot.note(349, f"Held-out recall gap: {gap:.2f} percentage points. All five held-out errors were male → female labels.")
    plot.save("class-performance.svg")


def deployment_pipeline(results):
    cloud = results["cloud_deployment"]
    e = results["evaluation"]["azure"]
    model = next(m for m in results["models"] if m["id"] == results["selected_model"])
    plot = Chart(387, "Cloud deployment pipeline", "The recorded selected checkpoint was exported, packaged and tested through a historical TensorFlow Serving deployment on Azure Container Instances.")
    plot.header("Cloud deployment pipeline", "Historical research deployment · no live endpoint")
    labels = [
        ("SavedModel", [f'Epoch {model["best_epoch"]} weights', "TensorFlow export"]),
        ("Local serving", ["TensorFlow Serving", "Local model test"]),
        ("Docker image", ["Package model", "Container image"]),
        ("Azure registry", ["Container Registry", "Image push"]),
        ("Azure instance", ["Container Instances", f'{cloud["vcpu"]} vCPU · {cloud["memory_gib"]} GiB RAM']),
    ]
    for i, (name, lines) in enumerate(labels):
        x = 34 + 181 * i
        plot.rect(x, 111, 168, 109, "#f6f9fc", 8, GRID)
        plot.rect(x, 111, 168, 7, TEAL if i == 4 else BLUE, 3)
        plot.text(x + 84, 146, name, 16, INK, True, "middle")
        for j, line in enumerate(lines):
            plot.text(x + 84, 171 + j * 22, line, 12, MUTED, False, "middle")
        if i < len(labels) - 1:
            plot.arrow(x + 170, 165, x + 179)
    plot.line(34, 244, 926, 244)
    plot.text(34, 275, "Reserved query pool", 16, bold=True)
    plot.text(34, 300, "9 images per recorded label · same RGB preprocessing", 14, MUTED)
    plot.text(926, 278, f'{e["correct"]}/{e["images"]} correct', 24, TEAL, True, "end")
    plot.text(926, 303, f'{pct(e["accuracy"])} accuracy', 15, MUTED, anchor="end")
    plot.note(330, "The cloud test established successful prediction serving, not population-wide generalisation.")
    plot.save("deployment-pipeline.svg")


def main():
    results = json.loads((ROOT / "results" / "experiment_results.json").read_text(encoding="utf-8"))
    FIGURES.mkdir(exist_ok=True)
    comparison(results, results["topology_comparison"], "CNN topology comparison", "Fixed training and validation pools · 10 epochs · best-loss checkpoint", "model-comparison.svg", "Wider first convolution had the lowest validation loss of the four topologies.", "wider_first_convolution_3x3")
    comparison(results, results["kernel_comparison"], "First convolution kernel size", "Same wider CNN and training setup · change the first kernel only", "kernel-comparison.svg", "The 5 × 5 kernel was selected at epoch 8 by minimum validation loss.", results["selected_model"])
    model_architecture(results)
    learning_curves(results)
    class_performance(results)
    deployment_pipeline(results)


if __name__ == "__main__":
    main()
