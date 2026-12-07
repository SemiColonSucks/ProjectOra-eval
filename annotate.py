import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

RAW_TXT = Path("TURN-1 Results.txt")
RAW_JSONL = Path("data/raw_messages.jsonl")
DATASET_JSONL = Path("data/dataset.jsonl")
AUDIT_LOG = Path("data/audit_log.jsonl")

HINGLISH_GLOSSARY = """
--- HINGLISH CHEAT SHEET ---
kal / kal tak       = tomorrow (future verb) OR yesterday (past verb like 'diya tha')
kal subah           = tomorrow morning (+1d 10:00)
parso / parso subah = day after tomorrow (+2d 18:00 / +2d 10:00)
aaj shaam / raat    = today evening (18:00) / tonight (22:00)
bhej dunga / dungi  = I WILL send (future promise)
kar dunga / dungi   = I WILL do (future promise)
karunga / karungi   = I WILL do (future promise)
bhej diya / ho gaya = ALREADY sent / DONE (past fact or DONE closure!)
diya tha / kiya tha = DID it in the past (past tense -> NOT a promise)
try karunga/dekhta  = I'll try / let's see (HEDGED -> NOT a promise)
koi ... kar do      = someone should do... (UNOWNED -> NOT a promise)
drop / cancel / mat = CANCELLED
pakka               = definitely / for sure
----------------------------
"""

HARD_NEG_MAP = {
    "1": "hedged_intent",
    "2": "unowned_suggestion",
    "3": "third_party_unconfirmed",
    "4": "sarcasm_or_joke",
    "5": "past_fact_or_request",
}


def clean_raw_file():
    RAW_JSONL.parent.mkdir(parents=True, exist_ok=True)
    if RAW_JSONL.exists():
        return
    if not RAW_TXT.exists():
        print(f"Error: Place '{RAW_TXT}' in this folder first.")
        sys.exit(1)
    rows = []
    for line in RAW_TXT.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            json.loads(line)  # verify valid JSON
            rows.append(line)
    RAW_JSONL.write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(f"Cleaned {len(rows)} raw messages into {RAW_JSONL}\n")


def parse_due_shortcut(val: str, msg_ts: str):
    val = val.strip()
    if not val:
        return None
    dt = datetime.fromisoformat(msg_ts)
    low = val.lower()
    if low == "eod":
        return dt.replace(hour=18, minute=0, second=0).isoformat()
    if low == "tonight":
        return dt.replace(hour=22, minute=0, second=0).isoformat()
    if low == "kal":
        return (dt + timedelta(days=1)).replace(hour=18, minute=0, second=0).isoformat()
    if low == "kal_subah":
        return (dt + timedelta(days=1)).replace(hour=10, minute=0, second=0).isoformat()
    if low == "parso":
        return (dt + timedelta(days=2)).replace(hour=18, minute=0, second=0).isoformat()
    if low == "parso_subah":
        return (dt + timedelta(days=2)).replace(hour=10, minute=0, second=0).isoformat()
    if low.startswith("+") and low.endswith("h"):
        return (dt + timedelta(hours=int(low[1:-1]))).isoformat()
    if low.startswith("+") and low.endswith("m"):
        return (dt + timedelta(minutes=int(low[1:-1]))).isoformat()
    # Shorthand: "12-04 17:00" -> "2026-12-04T17:00:00+05:30"
    if len(val) == 11 and val[2] == "-" and val[5] == " ":
        return f"2026-{val[:5]}T{val[6:]}:00+05:30"
    # Validate full ISO string
    datetime.fromisoformat(val)
    return val


def ask(prompt: str) -> str:
    while True:
        ans = input(prompt).strip()
        if ans == "?":
            print(HINGLISH_GLOSSARY)
            continue
        return ans


def load_jsonl(path: Path):
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def validate_dataset():
    rows = load_jsonl(DATASET_JSONL)
    if not rows:
        print("No annotated rows found yet.")
        return
    promises = {}
    errors = []
    for r in rows:
        for p in r.get("gold_promises", []):
            pid = p["promise_id"]
            if pid in promises:
                errors.append(f"Duplicate promise_id: {pid}")
            promises[pid] = (r["source"], r["timestamp"], p)
            if p["source_span"] not in r["text"]:
                errors.append(f"{r['msg_id']} ({pid}): source_span not verbatim in text")
            if p["due"]:
                try:
                    datetime.fromisoformat(p["due"])
                except ValueError:
                    errors.append(f"{r['msg_id']} ({pid}): invalid due ISO '{p['due']}'")
        for u in r.get("gold_updates", []):
            tid = u["target_promise_id"]
            if tid not in promises:
                errors.append(f"{r['msg_id']}: unknown target_promise_id '{tid}'")
            else:
                c_src, c_ts, _ = promises[tid]
                if r["timestamp"] <= c_ts:
                    errors.append(f"{r['msg_id']}: update timestamp <= creation timestamp of {tid}")
                if u["is_cross_source"] != (r["source"] != c_src):
                    errors.append(f"{r['msg_id']}: wrong is_cross_source flag for {tid}")
            if u["evidence_span"] not in r["text"] and u["evidence_span"] not in r["attachments"]:
                errors.append(f"{r['msg_id']}: evidence_span not in text or attachments")

    print(f"\nValidated {len(rows)} messages | {len(promises)} promises | {len(errors)} errors")
    for e in errors[:15]:
        print("  [ERR]", e)


def main():
    if "--validate" in sys.argv:
        validate_dataset()
        return

    clean_raw_file()
    raw = load_jsonl(RAW_JSONL)
    done = load_jsonl(DATASET_JSONL)
    done_ids = {r["msg_id"] for r in done}

    # Rebuild promise ledger from already-annotated rows
    open_promises = {}  # pid -> dict
    promise_meta = {}   # pid -> (source, timestamp)
    next_pid = 1
    for r in done:
        for p in r.get("gold_promises", []):
            pid = p["promise_id"]
            num = int(pid[1:])
            next_pid = max(next_pid, num + 1)
            open_promises[pid] = f"{p['owner']} -> {p['counterparty']}: {p['action']} (due: {p['due']})"
            promise_meta[pid] = (r["source"], r["timestamp"])
        for u in r.get("gold_updates", []):
            tid = u["target_promise_id"]
            if u["update_type"] in ("DONE", "CANCELLED"):
                open_promises.pop(tid, None)
            elif u["update_type"] == "RESCHEDULED" and tid in open_promises:
                open_promises[tid] += f" [MOVED -> {u['new_due']}]"

    print("Commands: Press ENTER to skip | Type '?' anytime for Hinglish glossary | Ctrl+C to save & pause\n")

    by_thread = {}
    for idx, msg in enumerate(raw):
        tid = msg["thread_id"]
        history = by_thread.setdefault(tid, [])
        if msg["msg_id"] in done_ids:
            history.append(msg)
            continue

        print("=" * 75)
        print(f"[{idx+1}/{len(raw)}] {msg['msg_id']} | {msg['source']} | {msg['timestamp']}")
        print(f"From: {msg['sender']} -> To: {msg['recipients']} | Subject: {msg['subject']}")
        if msg["attachments"]:
            print(f"Attachments: {msg['attachments']}")
        if history:
            print("--- Prior Context ---")
            for h in history[-2:]:
                print(f"  [{h['sender']}]: {h['text']}")
        print("--- CURRENT MESSAGE ---")
        print(f"  >>> {msg['text']}")
        print("-" * 75)

        gold_promises = []
        gold_updates = []
        hard_negatives = []

        # 1. Promises
        while True:
            add_p = ask("Add PROMISE? (y / Enter to skip): ").lower()
            if add_p != "y":
                break
            pid = f"P{next_pid:03d}"
            owner = ask(f"  owner [default={msg['sender']}]: ") or msg["sender"]
            default_cp = "team" if msg["recipients"] == ["group"] else (msg["recipients"][0] if len(msg["recipients"]) == 1 else "")
            cp = ask(f"  counterparty [default={default_cp or 'null'}]: ") or default_cp
            cp = None if cp.lower() in ("", "null", "none") else cp
            action = ask("  action (short verb phrase): ")
            while True:
                due_in = ask("  due (eod/tonight/kal/kal_subah/parso/parso_subah/+2h/12-04 17:00/Enter=null): ")
                try:
                    due = parse_due_shortcut(due_in, msg["timestamp"])
                    break
                except Exception as e:
                    print(f"    Invalid date ({e}), try again.")
            while True:
                span = ask("  source_span (exact substring, or 'all' for full text): ")
                if span.lower() == "all":
                    span = msg["text"]
                if span and span in msg["text"]:
                    break
                print("    Not found verbatim in text! Copy-paste exact substring.")
            p_obj = {
                "promise_id": pid,
                "owner": owner,
                "counterparty": cp,
                "action": action,
                "due": due,
                "source_span": span,
                "confidence": 1.0,
            }
            gold_promises.append(p_obj)
            open_promises[pid] = f"{owner} -> {cp}: {action} (due: {due})"
            promise_meta[pid] = (msg["source"], msg["timestamp"])
            next_pid += 1
            print(f"  Saved {pid}!")

        # 2. Updates (DONE / CANCELLED / RESCHEDULED)
        if open_promises:
            add_u = ask("Add STATE UPDATE? (y / Enter to skip / 'list' to view open): ").lower()
            if add_u == "list":
                for k, v in open_promises.items():
                    print(f"  {k}: {v}")
                add_u = ask("Add STATE UPDATE? (y / Enter to skip): ").lower()
            while add_u == "y":
                for k, v in open_promises.items():
                    print(f"  {k}: {v}")
                target = ask("  target_promise_id (e.g. P001): ").upper()
                if target not in promise_meta:
                    print("    Unknown ID.")
                    continue
                utype_in = ask("  type (1=DONE, 2=CANCELLED, 3=RESCHEDULED): ")
                utype = {"1": "DONE", "2": "CANCELLED", "3": "RESCHEDULED"}.get(utype_in)
                if not utype:
                    continue
                new_due = None
                if utype == "RESCHEDULED":
                    while True:
                        nd = ask("  new_due (eod/kal/kal_subah/12-04 17:00/etc): ")
                        try:
                            new_due = parse_due_shortcut(nd, msg["timestamp"])
                            break
                        except Exception as e:
                            print(f"    Invalid date ({e})")
                while True:
                    ev = ask("  evidence_span (verbatim substring, 'all', or 'att' for 1st attachment): ")
                    if ev.lower() == "all":
                        ev = msg["text"]
                    elif ev.lower() == "att" and msg["attachments"]:
                        ev = msg["attachments"][0]
                    if ev and (ev in msg["text"] or ev in msg["attachments"]):
                        break
                    print("    Not found in text or attachments!")
                c_src, _ = promise_meta[target]
                gold_updates.append({
                    "target_promise_id": target,
                    "update_type": utype,
                    "is_cross_source": (msg["source"] != c_src),
                    "new_due": new_due,
                    "evidence_span": ev,
                })
                if utype in ("DONE", "CANCELLED"):
                    open_promises.pop(target, None)
                else:
                    open_promises[target] += f" [MOVED -> {new_due}]"
                add_u = ask("Add ANOTHER state update? (y / Enter to skip): ").lower()

        # 3. Hard Negatives
        hn = ask("Hard negative? (1=hedged, 2=unowned, 3=3rd-party, 4=sarcasm, 5=past/req | comma-sep or Enter): ")
        if hn:
            for code in hn.split(","):
                if code.strip() in HARD_NEG_MAP:
                    hard_negatives.append(HARD_NEG_MAP[code.strip()])

        # 4. Optional Audit Note
        note = ask("Borderline audit note? (Enter to skip): ")
        if note:
            with AUDIT_LOG.open("a", encoding="utf-8") as af:
                af.write(json.dumps({"msg_id": msg["msg_id"], "note": note}) + "\n")

        # Save row immediately
        out_row = dict(msg)
        out_row["gold_promises"] = gold_promises
        out_row["gold_updates"] = gold_updates
        out_row["hard_negative_tags"] = hard_negatives
        with DATASET_JSONL.open("a", encoding="utf-8") as df:
            df.write(json.dumps(out_row, ensure_ascii=False) + "\n")

        history.append(msg)

    print("\nAll messages annotated! Running validator...")
    validate_dataset()


if __name__ == "__main__":
    main()