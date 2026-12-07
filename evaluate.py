import argparse
import json
import statistics
from pathlib import Path
from models import OllamaBackend, GroqBackend

DATASET_PATH = Path("data/dataset.jsonl")
RESULTS_DIR = Path("results")


def token_overlap(a: str, b: str) -> float:
    sa = set(a.lower().split())
    sb = set(b.lower().split())
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / max(len(sa), len(sb))


def prf1(tp: int, fp: int, fn: int):
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return p, r, f1


def run_backend(backend, rows, out_path: Path):
    RESULTS_DIR.mkdir(exist_ok=True)
    by_thread = {}
    open_gold = {}

    # Load existing progress if resuming
    existing = {}
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                existing[rec["msg_id"]] = rec
    records = []

    print(f"\nRunning {backend.name} on {len(rows)} messages ({len(existing)} already saved)...")
    for i, row in enumerate(rows, 1):
        tid = row["thread_id"]
        history = by_thread.setdefault(tid, [])

        if row["msg_id"] in existing:
            records.append(existing[row["msg_id"]])
        else:
            pred, latency, in_tok, out_tok = backend.predict(row, history, open_gold)
            rec = {
                "msg_id": row["msg_id"],
                "latency": latency,
                "in_tok": in_tok,
                "out_tok": out_tok,
                "pred_promises": [p.model_dump() for p in pred.promises],
                "pred_updates": [u.model_dump() for u in pred.updates],
            }
            records.append(rec)
            with out_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            if i % 10 == 0 or i == len(rows):
                print(f"  [{i}/{len(rows)}] last={latency:.2f}s | open_ledger={len(open_gold)}")

        # Advance causal history and gold open-promise ledger
        history.append(row)
        for p in row.get("gold_promises", []):
            open_gold[p["promise_id"]] = p
        for u in row.get("gold_updates", []):
            if u["update_type"] in ("DONE", "CANCELLED"):
                open_gold.pop(u["target_promise_id"], None)
            elif u["update_type"] == "RESCHEDULED" and u["target_promise_id"] in open_gold:
                open_gold[u["target_promise_id"]] = dict(
                    open_gold[u["target_promise_id"]], due=u["new_due"]
                )

    return records


def score(rows, records, backend):
    gold_by_id = {r["msg_id"]: r for r in rows}
    ext_tp = ext_fp = ext_fn = 0
    upd_tp = upd_fp = upd_fn = 0
    date_day_ok = date_exact_ok = date_total = 0

    for rec in records:
        g = gold_by_id[rec["msg_id"]]
        # 1. Extraction matching (same owner + span/action overlap)
        g_ps = list(g.get("gold_promises", []))
        matched_g = set()
        for pp in rec["pred_promises"]:
            hit = None
            for idx, gp in enumerate(g_ps):
                if idx in matched_g:
                    continue
                same_owner = pp["owner"].strip().lower() == gp["owner"].strip().lower()
                span_ok = token_overlap(pp["source_span"], gp["source_span"]) >= 0.35
                act_ok = token_overlap(pp["action"], gp["action"]) >= 0.35
                if same_owner and (span_ok or act_ok):
                    hit = idx
                    break
            if hit is not None:
                matched_g.add(hit)
                ext_tp += 1
                # Dual temporal accuracy on matched promises
                date_total += 1
                gd, pd = g_ps[hit]["due"], pp["due"]
                if gd is None and pd is None:
                    date_day_ok += 1
                    date_exact_ok += 1
                elif gd and pd:
                    if gd[:10] == pd[:10]:
                        date_day_ok += 1
                    if gd[:16] == pd[:16]:
                        date_exact_ok += 1
            else:
                ext_fp += 1
        ext_fn += len(g_ps) - len(matched_g)

        # 2. Closing / Lifecycle matching
        g_us = {(u["target_promise_id"], u["update_type"]) for u in g.get("gold_updates", [])}
        p_us = {(u["target_promise_id"], u["update_type"]) for u in rec["pred_updates"]}
        upd_tp += len(g_us & p_us)
        upd_fp += len(p_us - g_us)
        upd_fn += len(g_us - p_us)

    ep, er, ef1 = prf1(ext_tp, ext_fp, ext_fn)
    up, ur, uf1 = prf1(upd_tp, upd_fp, upd_fn)
    med_lat = statistics.median(r["latency"] for r in records)
    tot_in = sum(r["in_tok"] for r in records)
    tot_out = sum(r["out_tok"] for r in records)
    cost_total = (tot_in / 1e6) * backend.cost_in_per_m + (tot_out / 1e6) * backend.cost_out_per_m
    cost_1k = cost_total * (1000.0 / len(records))

    return {
        "name": backend.name,
        "ext_p": ep, "ext_r": er, "ext_f1": ef1,
        "upd_p": up, "upd_r": ur, "upd_f1": uf1,
        "day_acc": date_day_ok / date_total if date_total else 0.0,
        "exact_acc": date_exact_ok / date_total if date_total else 0.0,
        "med_lat": med_lat,
        "cost_1k": cost_1k,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="Run on first N messages for smoke test")
    args = parser.parse_args()

    rows = [json.loads(l) for l in DATASET_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    rows.sort(key=lambda r: r["timestamp"])
    if args.limit:
        rows = rows[: args.limit]

    backends = [
        (OllamaBackend(), RESULTS_DIR / "preds_ollama.jsonl"),
        (GroqBackend(), RESULTS_DIR / "preds_groq.jsonl"),
    ]

    summary = []
    for backend, path in backends:
        recs = run_backend(backend, rows, path)
        summary.append(score(rows, recs, backend))

    print("\n" + "=" * 98)
    print(f"{'Model':<26} | {'Ext P/R/F1':<17} | {'Close P/R/F1':<17} | {'Day/Exact':<11} | {'Med Lat':<7} | {'$/1k'}")
    print("-" * 98)
    for s in summary:
        ext = f"{s['ext_p']:.2f}/{s['ext_r']:.2f}/{s['ext_f1']:.2f}"
        cls = f"{s['upd_p']:.2f}/{s['upd_r']:.2f}/{s['upd_f1']:.2f}"
        dt = f"{s['day_acc']*100:4.0f}%/{s['exact_acc']*100:4.0f}%"
        print(f"{s['name']:<26} | {ext:<17} | {cls:<17} | {dt:<11} | {s['med_lat']:5.2f}s  | ${s['cost_1k']:.4f}")
    print("=" * 98)


if __name__ == "__main__":
    main()