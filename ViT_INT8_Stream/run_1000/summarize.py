"""Collect the results of all runs in logs/ into results/summary.txt and results/summary.csv."""
import csv
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOGS, OUT = HERE / "logs", HERE / "results"
TESTS = [("smoke", "first image, all heads, all-heads hardware"),
         ("keep_all", "all heads, all-heads hardware"),
         ("prune4", "4 heads pruned, pruned hardware"),
         ("prune4_generic", "4 heads pruned, all-heads hardware"),
         ("stress", "all heads, random input gaps and output backpressure (30%)")]


def grab(text, pattern, default="-"):
    m = re.search(pattern, text)
    return m.group(1).strip() if m else default


def main():
    OUT.mkdir(exist_ok=True)
    rows = []
    for name, desc in TESTS:
        log = LOGS / f"{name}.log"
        if not log.exists():
            rows.append({"test": name, "description": desc, "result": "NOT RUN"})
            continue
        t = log.read_text(errors="replace")
        buf = re.findall(r"buffer check image 0, block \d+, \w+\s*= (\d+) / (\d+) values wrong", t)
        stage = re.findall(r"stage check image 0, \w+ \d*\s*= (\d+) / (\d+) rows wrong", t)
        result = "PASS" if "RESULT: PASS" in t else ("FAIL" if "RESULT:" in t or "TIMEOUT" in t else "INCOMPLETE")
        rows.append({
            "test": name, "description": desc, "result": result,
            "images": grab(t, r"received_images\s*=\s*(\d+ / \d+)"),
            "golden_mismatch": grab(t, r"golden_mismatch_count\s*=\s*(\d+)"),
            "logit_max_abs_diff": grab(t, r"golden_logits_max_abs_diff\s*=\s*(\d+)"),
            "label_accuracy": grab(t, r"label_accuracy\s*=\s*(\d+ / \d+)"),
            "float_pred_mismatch": grab(t, r"float_model_pred_mismatch\s*=\s*(\d+)"),
            "latency_first": grab(t, r"latency_image_0\s*=\s*(\d+)"),
            "latency_min_avg_max": grab(t, r"latency_all_images\s*=\s*(.*?) cycles"),
            "cycles_between_results": grab(t, r"cycles_between_results\s*=\s*([\d.]+)"),
            "stage_rows_wrong": f"{sum(int(a) for a, _ in stage)} / {sum(int(b) for _, b in stage)}" if stage else "-",
            "buffer_values_wrong": f"{sum(int(a) for a, _ in buf)} / {sum(int(b) for _, b in buf)}" if buf else "-",
            "errors": str(len(re.findall(r"\*\* Error", t))),
        })
    keys = ["test", "description", "result", "images", "golden_mismatch", "logit_max_abs_diff", "label_accuracy",
            "float_pred_mismatch", "latency_first", "latency_min_avg_max", "cycles_between_results",
            "stage_rows_wrong", "buffer_values_wrong", "errors"]
    with open(OUT / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})
    lines = ["ViT INT8 streaming RTL, large test run", "=" * 40]
    acc = LOGS / "make_data.log"
    if acc.exists():
        lines += ["Python golden model on the exported images:"] + ["  " + l for l in acc.read_text().splitlines() if l.startswith("[")] + [""]
    for r in rows:
        lines.append(f"[{r['result']}] {r['test']}: {r['description']}")
        for k in keys[3:]:
            if k in r:
                lines.append(f"    {k:24s} {r[k]}")
        lines.append("")
    overall = all(r["result"] == "PASS" for r in rows)
    lines.append("OVERALL: " + ("ALL PASS" if overall else "NOT ALL PASS (see logs/)"))
    (OUT / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
