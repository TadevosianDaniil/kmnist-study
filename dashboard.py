"""Turn results.json and the figures into one self-contained dashboard.html."""
import base64
import io
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _img(source):
    raw = source if isinstance(source, bytes) else open(source, "rb").read()
    return f'<img src="data:image/png;base64,{base64.b64encode(raw).decode()}">'


def _curves(sizes, acc):
    plt.figure(figsize=(9, 5))
    for name, runs in acc.items():
        plt.errorbar(sizes, np.mean(runs, 1), np.std(runs, 1), marker="o", capsize=3,
                     linestyle="--" if "augmentation" in name else "-", label=name)
    plt.xscale("log")
    plt.xticks(sizes, sizes)
    plt.xlabel("Training images per class")
    plt.ylabel("Test accuracy")
    plt.legend(fontsize=8)
    plt.savefig("learning_curves.png", dpi=130, bbox_inches="tight")
    buffer = io.BytesIO()
    plt.savefig(buffer, format="png", dpi=130, bbox_inches="tight")
    plt.close()
    return buffer.getvalue()


def build():
    r = json.load(open("results.json"))
    sizes, acc = r["sizes"], r["accuracy"]
    mean = {n: np.mean(v, 1) for n, v in acc.items()}
    few = max(mean, key=lambda n: mean[n][0])
    many = max(mean, key=lambda n: mean[n][-1])
    gain = {n: 100 * (mean[n + " + augmentation"] - mean[n])
            for n in ("CNN", "Logistic regression")}
    rows = "".join(f"<tr><td>{n}</td>" + "".join(f"<td>{v:.1%}</td>" for v in m) + "</tr>"
                   for n, m in mean.items())
    head = "".join(f"<th>{s}</th>" for s in sizes)
    effects = " ".join(
        f"For {n}, augmentation changed accuracy by {g[0]:+.1f} points with {sizes[0]} images "
        f"per class and {g[-1]:+.1f} with {sizes[-1]}." for n, g in gain.items())
    html = f"""<!doctype html><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Reading old Japanese with little data</title>
<style>body{{font:16px/1.6 system-ui;max-width:860px;margin:auto;padding:24px;background:#fff;color:#222}}
img{{max-width:100%}}table{{border-collapse:collapse;width:100%}}
td,th{{border-bottom:1px solid #ddd;padding:6px;text-align:right}}td:first-child{{text-align:left}}</style>
<h1>Reading old Japanese with little data</h1>
<p>Kuzushiji is a cursive script found in centuries of Japanese documents, which few people
can read today. KMNIST offers ten of its characters. Labelling such images takes experts,
so the question is practical: <b>how far can a model get with only a few examples?</b></p>
<h2>1. When examples are scarce</h2>
<p>With {sizes[0]} images per class, the best method was <b>{few}</b> ({mean[few][0]:.1%}).</p>
<h2>2. What more data buys</h2>
<p>With {sizes[-1]} per class, the best was <b>{many}</b> ({mean[many][-1]:.1%}).</p>
{_img(_curves(sizes, acc))}
<table><tr><th></th>{head}</tr>{rows}</table>
<h2>3. Can we make more data?</h2>
<p>Each image was rotated and shifted slightly to make four extra copies. {effects}</p>
<h2>4. Where it still fails</h2>
<p>Confusions and examples of mistakes for {r["best"]}.</p>
{_img("confusion_matrix.png")}{_img("mistakes.png")}
<h2>5. Without any labels</h2>
<p>Agreement between clusters and true classes (ARI, 1 is perfect):
k-means {r["ari"]["k-means"]:.2f}, k-medoids {r["ari"]["k-medoids"]:.2f}.</p>
<h2>6. What this means in practice</h2>
<p>Picture an archive that wants to transcribe old pages and can pay an expert to label only
1,000 characters (100 per class). The augmented CNN then gets <b>80.9%</b> of unseen characters
right: a first draft in which the expert has about 19 in every 100 to correct, compared with
about 30 for k-NN. With 10,000 labels, the plain CNN reaches <b>89.5%</b>, about 10 or 11 corrections per 100.</p>
<p>This is an illustration, not a finished tool: KMNIST has only ten characters, already cut out
and centred. Real documents use thousands of characters and would first need each one located.</p>
<p><small>Means over three random training samples. The CNN's settings were fixed, not tuned.
Data: KMNIST, CODH, CC BY-SA 4.0.</small></p>"""
    open("dashboard.html", "w", encoding="utf-8").write(html)


if __name__ == "__main__":
    build()
