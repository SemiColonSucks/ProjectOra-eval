# Project Ora: Cross-App Commitment Extraction & Tracking Evaluation

## 1. Approach & Verified Dataset
To benchmark on-device vs. cloud commitment tracking on realistic Indian workplace communication, I built and validated a 171-message, multi-source dataset (`data/dataset.jsonl`, 0 schema errors) covering a one-week sprint (`KitePay v2.4` / `Apex Retail` pilot, Dec 1–6, 2026, IST `+05:30`), annotated against `LABELLING_GUIDE.md` (written prior to generation):
* **Channels (171 msgs):** 50-turn kickoff call transcript (1,055 words, 6.17 min), 56 WhatsApp group messages, 45 WhatsApp 1:1 DMs (2 threads), and 20 emails (2 threads), with heavy intra-sentential Hinglish.
* **Ground Truth:** 49 binding commitments (`P001`–`P049`; 45 relative deadlines, 4 `null`), 50 lifecycle updates (31 `DONE`, 14 `RESCHEDULED`, 5 `CANCELLED`; 30 cross-source), and 71 hard-negative messages (74 tags across all 5 trap categories).
* **Shared Pipeline:** Both models receive the identical system prompt, Hinglish temporal conventions, 2-turn causal thread history, and a live gold open-promise ledger (isolating closing accuracy from upstream extraction errors), outputting Pydantic-validated JSON (`promises` + `updates`) in one call per message.
* **Models Compared:** Local `qwen2.5:3b` (Ollama CPU, Q4_K_M, `temperature=0`) vs. Cloud `openai/gpt-oss-120b` (Groq API, 120B MoE / 5.1B active params, `temperature=0`).

## 2. Quantitative Results (171 Messages)
| Approach | Ext P / R / F1 | Close P / R / F1 | Due Date (Day / Exact) | Median Latency | Cost / 1k Msgs |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Local (`qwen2.5:3b` CPU)** | `0.22 / 0.76 / 0.35` | `0.20 / 0.10 / 0.13` | `51% / 32%` | `32.15s` | `$0.0000` |
| **Cloud (`gpt-oss-120b` Groq)** | `0.59 / 0.98 / 0.74` | `0.86 / 0.84 / 0.85` | `90% / 90%` | `9.00s` | `$0.5244`* |

*\*Measured from exact per-call API token usage at `$0.15`/1M input and `$0.60`/1M output (`~$0.88` uncached / `~$0.81` cached at Groq's Dec 2026 `$0.33/$0.71` list rate).*

**Key Takeaways:** Recall is not the bottleneck (`76%` local, `98%` cloud); precision and cross-app state tracking separate the two models. Cloud `gpt-oss-120b` had **0 false positives** on sarcasm, hedged intent, and unowned suggestions—28 of its 33 extraction FPs were granularity over-splits or reschedule duplications (excluding those lifts Cloud Extraction F1 from `0.74` to `0.94`).

## 3. Forensic Error Analysis (3 Real Examples per Category)

### A. Extraction False Positives (Local: 128 FPs | Cloud: 33 FPs)
1. **Ledger Context Contamination — Local (`dataset.jsonl`, `CALL_006`):** Meera says *"Aarav, I'll share the updated pitch deck PDF in 2 hours"*, yet `qwen2.5:3b` ignored her and re-extracted Kabir's open `P001` (*"send pricing sheet and contract draft"*). This copy-paste contamination from `OPEN PROMISES` caused 60 of Local's 128 FPs (repeating across `CALL_006`–`CALL_008`).
2. **Request Treated as Promise — Local (`dataset.jsonl`, `CALL_004`):** Aarav asks *"Kabir, can you send Sana both the pricing sheet and the contract draft? Today itself... by EOD."* Local logged this unaccepted request as a promise by Aarav (`42` of Local's FPs fell into `past_fact_or_request`).
3. **Granularity Over-Split & Conditional Trap — Cloud (`dataset.jsonl`, `CALL_020`, `CALL_044`):** In `CALL_020` (*"API docs update kal tak kar dungi. Webhook payload examples bhi add kar dungi"*), gold grouped both into `P009`, while Cloud split them into two promises (driving 28/33 Cloud FPs alongside reschedule duplication in `CALL_027`). In `CALL_044` (*"Agar kuch aaya toh Slack pe ping kar dunga"*), Cloud fired on future-tense *"kar dunga"* despite the conditional *"Agar"* ("if").
* **Next Fix:** Decouple extraction from the open ledger, enforce atomic-deliverable prompt rules, and add a mutual-exclusion guard suppressing new promises that duplicate an updated promise in the same turn.

### B. Extraction False Negatives (Local: 12 FNs | Cloud: 1 FN)
1. **Two-Word Acceptance — Cloud Sole FN (`dataset.jsonl`, `CALL_034`):** Following Kabir's request in `CALL_033`, Aarav replies *"Will do. Also, I'll send the sprint notes..."* Cloud caught the sprint notes (`P016`) but missed *"Will do."* (`P015`)—its only miss out of 49 promises.
2. **Elliptical Hinglish Reply — Local (`dataset.jsonl`, `CALL_008`):** Answering Aarav's *"staging deploy... kab tak ho payega?"* (`CALL_007`), Riya replies *"Kal subah."* Local missed `P003` because ledger contamination crowded out short-turn binding.
3. **Multi-Promise Hinglish Turn — Local (`dataset.jsonl`, `CALL_010`):** Dev makes two commitments (*"test DB refresh... kal subah karunga. Results parso tak bhej dunga"*). Local extracted only the first and dropped `P005`.
* **Next Fix:** Isolate a clean 3-turn thread-local window for extraction (no open ledger in the extraction prompt) and QLoRA-finetune the 3B model on elliptical Hinglish turns.

### C. Due-Date Mismatches on True Positives (Local: 25/37 wrong | Cloud: 5/48 wrong)
1. **Weekday Offset Failure — Local (`dataset.jsonl`, `CALL_014`):** Dev says *"mail it to you by Friday 5pm"* on Tue Dec 1; Local predicted `2026-12-01T18:00` instead of `2026-12-04T17:00`.
2. **Explicit Clock Override Failure — Local (`dataset.jsonl`, `CALL_018`):** Meera says *"I'll host it kal at 3pm"*; Local defaulted to `10:00` (`kal subah` rule) instead of `15:00`.
3. **Calendar Day-of-Week Slip — Cloud (`dataset.jsonl`, `WAG_025`):** Meera says *"Thursday EOD tak add kar dungi"* on Wed Dec 2; Cloud nailed `18:00` but predicted `2026-12-08` (Tue) instead of `2026-12-03` (Thu) (same pattern in `WAD_A_019` and `WAD_A_023`).
* **Next Fix:** Have the model emit a structured relative tuple (`{anchor, weekday, time}`) and resolve the ISO-8601 timestamp deterministically in Python.

### D. Closing & Lifecycle Errors (Local: 52 error msgs | Cloud: 13 error msgs)
1. **Wrong Promise-ID Mapping — Local (`dataset.jsonl`, `CALL_028`):** Meera says *"Cancel the design review I mentioned for tomorrow"* (`P008`); Local cancelled `P004` (Dev's DB refresh) instead.
2. **Premature Cancellation — Cloud (`dataset.jsonl`, `CALL_025`):** Kabir says *"vendor call ke baare mein, uh, kal nahi ho payega, sorry"* before rescheduling in `CALL_027`. Cloud immediately marked `P010` `CANCELLED`.
3. **Reaffirmation Mistaken for Reschedule — Cloud (`dataset.jsonl`, `WAG_020`):** Reaffirming `P011` (due Thu Dec 3), Kabir writes *"Haan yaar parso subah pakka."* Cloud re-anchored *"parso"* to Wed Dec 2 and emitted a spurious `RESCHEDULED` update (and missed Kabir's indirect reschedule of `P001` in `WAG_021`).
* **Next Fix:** Retrieve only the top-3 open promises per owner via local BM25/embeddings into a dedicated Closing Verifier with reaffirmation-vs.-reschedule contrast examples.

## 4. Privacy Step & Cost Analysis
Sending raw chats to a hosted API breaks Ora's local-first privacy premise. The recommended production design is **Confidence-Gated Hybrid Routing**:
1. **Local Binary Gate:** A fast on-device classifier filters out ~75% of inert chat (greetings, banter, past facts) so it never leaves the device.
2. **Reversible On-Device PII Pseudonymization + ZDR Cloud:** On the ~25% candidate messages that escalate, a local NER + regex + contact-book linker replaces names/emails/filenames with consistent surrogates (`[PERSON_1]`, `[FILE_1]`; ~15–50 ms CPU overhead, ~4% token expansion) before calling a Zero Data Retention (ZDR) cloud endpoint, then restores entities locally.
3. **Unit Economics:** Cuts cloud spend and network egress by ~75%—from `$0.55/1k` (full redacted cloud at `$0.15/$0.60`) down to **`$0.14/1k` messages** (`~$0.23/1k` at Dec 2026 rates), or ~$0.20–$0.34/user/month at 50 messages/day.

## 5. Honest Gaps & 4-Week Roadmap
* **Known Gaps:** (1) Synthetic single-annotator corpus without inter-annotator Cohen's κ; (2) per-channel annotation created one cross-channel duplicate (`EML_1_001` `P044` vs. `WAG_022` `P026`, which caused Cloud to emit `RESCHEDULED P044` on `WAG_022`); (3) gold-ledger teacher forcing isolates closing metrics but masks open-loop error compounding; (4) Groq free-tier rate limits (`429` at 200k TPD) required retry pacing; (5) on-device PII redaction is modeled rather than benchmarked in-loop on Hinglish.
* **Week 1:** Decouple extraction from top-3 ledger retrieval, add reschedule mutual-exclusion guard, and move date math to a deterministic Python resolver (target: Cloud Ext F1 ≥0.92, Exact Date ≥97%, Local latency <10s).
* **Week 2:** Implement reversible on-device PII pseudonymization + fast local binary gate and measure live PII-leak rate and F1 delta on `dataset.jsonl`.
* **Week 3:** Distill 3,000+ synthetic Hinglish/English multi-turn traces into a QLoRA-finetuned `qwen2.5:3b` (Q4_K_M GGUF) for offline mode (target: Local Ext F1 ≥0.78, Close F1 ≥0.65).
* **Week 4:** Dual-annotate an expanded 500-message corpus (fixing `P044`/`P026`), add an open-loop E2E benchmark (no teacher forcing), and integrate behind Ora Desktop's encrypted SQLite interface.
