import json
from collections import Counter
from pathlib import Path
from evaluate import token_overlap

DATASET = [json.loads(l) for l in Path("data/dataset.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
GOLD = {r["msg_id"]: r for r in DATASET}


def analyze(name: str, pred_path: Path):
    preds = [json.loads(l) for l in pred_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    fp_tags = Counter()
    fps, fns, date_errs, close_errs = [], [], [], []

    for rec in preds:
        mid = rec["msg_id"]
        g = GOLD[mid]
        g_ps = list(g.get("gold_promises", []))
        matched_g = set()

        for pp in rec["pred_promises"]:
            hit = None
            for idx, gp in enumerate(g_ps):
                if idx in matched_g:
                    continue
                same_owner = pp["owner"].strip().lower() == gp["owner"].strip().lower()
                if same_owner and (
                    token_overlap(pp["source_span"], gp["source_span"]) >= 0.35
                    or token_overlap(pp["action"], gp["action"]) >= 0.35
                ):
                    hit = idx
                    break
            if hit is not None:
                matched_g.add(hit)
                gd, pd = g_ps[hit]["due"], pp["due"]
                if (gd is None) != (pd is None) or (gd and pd and gd[:16] != pd[:16]):
                    date_errs.append((mid, g["text"], gd, pd))
            else:
                tags = g.get("hard_negative_tags") or ["untagged_or_duplicate"]
                for t in tags:
                    fp_tags[t] += 1
                fps.append((mid, tags, g["text"], pp))

        for idx, gp in enumerate(g_ps):
            if idx not in matched_g:
                fns.append((mid, g["text"], gp))

        g_us = {(u["target_promise_id"], u["update_type"]) for u in g.get("gold_updates", [])}
        p_us = {(u["target_promise_id"], u["update_type"]) for u in rec["pred_updates"]}
        if g_us != p_us:
            close_errs.append((mid, g["text"], list(g_us - p_us), list(p_us - g_us)))

    print(f"\n{'='*70}\nERROR ANALYSIS: {name}\n{'='*70}")
    print(f"Extraction FPs: {len(fps)} | Breakdown by tag: {dict(fp_tags)}")
    print(f"Extraction FNs: {len(fns)}")
    print(f"Date mismatches (on TPs): {len(date_errs)}")
    print(f"Closing error messages: {len(close_errs)}")

    print("\n--- Sample FPs (up to 5) ---")
    for mid, tags, txt, pp in fps[:5]:
        print(f"  [{mid}] tags={tags} | pred={pp['owner']}: '{pp['action']}' | text='{txt[:90]}'")

    print("\n--- Sample FNs (up to 5) ---")
    for mid, txt, gp in fns[:5]:
        print(f"  [{mid}] gold={gp['owner']}: '{gp['action']}' | text='{txt[:90]}'")

    print("\n--- Sample Date Mismatches (up to 4) ---")
    for mid, txt, gd, pd in date_errs[:4]:
        print(f"  [{mid}] gold={gd} vs pred={pd} | text='{txt[:80]}'")

    print("\n--- Sample Closing Errors (up to 4) ---")
    for mid, txt, missed, extra in close_errs[:4]:
        print(f"  [{mid}] missed={missed} extra={extra} | text='{txt[:80]}'")


analyze("Local qwen2.5:3b", Path("results/preds_ollama.jsonl"))
analyze("Cloud gpt-oss-120b", Path("results/preds_groq.jsonl"))