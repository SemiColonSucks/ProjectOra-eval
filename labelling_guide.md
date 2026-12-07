# Project Ora Commitment Annotation Guide (v1.2)

## 1. Core Definition & Causal Context
A **promise** is an explicit, binding commitment where a named `owner` agrees to execute a concrete future `action` for a `counterparty`, optionally with a deadline (`due`). Annotate under **strict causal context**: use prior messages only to resolve pronouns, implicit counterparties, or prior requests, and never look ahead to retroactively erase a cancelled promise or resolve an ambiguous deadline.

## 2. Inclusion & Exclusion Rules (Hard Cases)
| Category | Example | Decision | Rule |
| :--- | :--- | :---: | :--- |
| **Direct Self-Commitment** | *"I'll send the deck tonight"* / *"Main kal subah PR merge kar dunga"* | **INCLUDE** | Explicit first-person future commitment with a concrete deliverable. |
| **Explicit Acceptance** | Prior: *"Can you share the invoice?"* → Reply: *"Sure, by 4pm"* / *"Kal subah."* | **INCLUDE** | Affirmative reply to a prior request creates a binding promise; inherit action/counterparty from prior turn. |
| **Hedged Intent** | *"I'll try to review it tonight"* / *"Dekhta hoon"* | **EXCLUDE** | Tentative or best-effort language lacks binding accountability. |
| **Unowned Suggestion** | *"Someone should fix staging"* / *"Koi update kar do"* | **EXCLUDE** | No identifiable accountable owner. |
| **Third-Party (Unconfirmed)** | *"Dev will do it"* (Dev has not confirmed) | **EXCLUDE** | Excluded to avoid false accountability on unconsenting teammates. |
| **Sarcasm / Joke** | *"Meri deploy bhi tu hi kar de bro, haha"* | **EXCLUDE** | Non-serious banter or hyperbole. |
| **Past Fact / Pure Request** | *"Kal deploy kar diya tha"* / *"Can you send...?"* | **EXCLUDE** | Past reports (unless closing an open promise) and unaccepted requests. |
| **Cancelled Promise** | Msg 1: *"I'll host design review"* → Msg 2: *"Cancel design review"* | **INCLUDE 1, UPDATE 2** | Msg 1 stays a valid promise under causal context; Msg 2 emits `CANCELLED`. |

## 3. Schema & Span Distinction
* **Extraction (`gold_promises`):** `owner` (normalized first name), `counterparty` (first name, `"team"`, `"client"`, or `null`), `action`, `due` (ISO 8601 `+05:30` or `null`), `source_span` (exact verbatim substring proving the promise), `confidence` (`1.0` in gold).
* **Updates (`gold_updates`):** `target_promise_id`, `update_type` (`DONE` | `CANCELLED` | `RESCHEDULED`), `new_due` (ISO 8601 if `RESCHEDULED`, else `null`), `evidence_span` (exact verbatim substring or attachment filename proving the state change).

## 4. Temporal Normalization (Shared Benchmark Conventions, IST `+05:30`)
Anchor all relative times to `msg.timestamp`. Passed identically in the prompt to all evaluated models:
* **`"kal"` / `"parso"` hierarchy:** (1) Check verb tense (`bhej dunga` → `+1d`, `bhej diya tha` → past); (2) if verbless, resolve via immediately preceding question; (3) if still ambiguous, set `due: null`.
* **Clock defaults:** `"in N hours/min"` = exact arithmetic; `"by EOD"` / `"aaj shaam tak"` = same day `18:00`; `"tonight"` / `"aaj raat tak"` = same day `22:00`; `"kal subah"` = `+1d 10:00`; `"kal"` / `"kal tak"` = `+1d 18:00`; `"parso subah"` = `+2d 10:00`; `"parso"` / `"parso tak"` = `+2d 18:00`; weekday (`"Friday 5pm"`, `"next Monday"`) = next chronological occurrence (`18:00` if no clock time); vague (`"soon"`, `"ASAP"`, `"next week"`) = `null`.
* **Dual scoring:** Report both Calendar-Day Match (`YYYY-MM-DD`) and Exact Timestamp Match (`YYYY-MM-DDTHH:MM`).

## 5. Lifecycle Updates & Partial Completion
A chronologically later message (same app or cross-app) updates an open promise via `target_promise_id`:
* **`DONE`:** Explicit completion (*"sent!"*, *"done bro"*) or matching attachment. Multi-deliverable promises (e.g., pricing sheet AND contract) close **only when all deliverables are sent**; sending one leaves it `OPEN`.
* **`CANCELLED`:** Explicit withdrawal (*"cancel"*, *"drop kar rahi hoon"*).
* **`RESCHEDULED`:** Deadline shifted without cancelling; populate `new_due`.