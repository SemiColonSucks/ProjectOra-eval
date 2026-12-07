import json
import os
import time
import requests
from dotenv import load_dotenv
from openai import OpenAI
from schemas import MessageAnalysis

load_dotenv()

SYSTEM_PROMPT = """You are Project Ora's commitment extraction and tracking engine.
Output ONLY valid JSON matching this schema:
{
  "promises": [{"owner": "string", "counterparty": "string|null", "action": "string", "due": "YYYY-MM-DDTHH:MM:SS+05:30|null", "source_span": "verbatim substring from CURRENT MESSAGE", "confidence": 0.95}],
  "updates": [{"target_promise_id": "P001", "update_type": "DONE|CANCELLED|RESCHEDULED", "new_due": "YYYY-MM-DDTHH:MM:SS+05:30|null", "evidence_span": "verbatim substring from CURRENT MESSAGE or attachment"}]
}

EXTRACTION RULES (for "promises"):
- Extract ONLY NEW explicit, binding future commitments made by the sender of CURRENT MESSAGE (never extract from PRIOR CONTEXT, and NEVER copy items from OPEN PROMISES into "promises").
- EXCLUDE: hedged intent ("I'll try", "dekhta hoon", "maybe"), unowned suggestions ("someone should", "koi kar do"), unconfirmed third-party promises ("Dev will do it"), sarcasm/jokes, past facts ("kal deploy kar diya tha"), and pure requests ("can you send...?").
- Verbless "kal" / "kal subah" in CURRENT MESSAGE counts ONLY if PRIOR CONTEXT explicitly asked the sender for a future deadline.
- source_span MUST be an exact verbatim substring of CURRENT MESSAGE text.

SHARED TEMPORAL CONVENTIONS (IST +05:30, anchored to CURRENT MESSAGE timestamp):
Calendar: 2026-12-01=Tue, 12-02=Wed, 12-03=Thu, 12-04=Fri, 12-05=Sat, 12-06=Sun, 12-07=Mon.
- "in N hours" / "N ghante mein" / "N min mein" -> exact arithmetic addition to timestamp
- "by EOD" / "aaj shaam tak" -> same day 18:00:00+05:30
- "tonight" / "aaj raat tak" -> same day 22:00:00+05:30
- "kal subah" / "tomorrow morning" -> +1 day 10:00:00+05:30
- "kal" / "kal tak" / "by tomorrow" (future) -> +1 day 18:00:00+05:30
- "parso subah" -> +2 days 10:00:00+05:30 | "parso" / "parso tak" -> +2 days 18:00:00+05:30
- Weekday ("Friday 5pm", "next Monday") -> next chronological occurrence (default 18:00:00 if no time)
- Vague ("soon", "ASAP", "next week") -> null

LIFECYCLE UPDATE RULES (for "updates"):
- Check ONLY whether CURRENT MESSAGE completes (DONE), cancels (CANCELLED), or reschedules (RESCHEDULED + new_due) an item in OPEN PROMISES. If not, return "updates": [].
- PARTIAL COMPLETION: If a promise has two deliverables (e.g. pricing sheet AND contract) and only one is sent, do NOT mark it DONE.
"""


def build_user_prompt(msg: dict, history: list, open_promises: dict) -> str:
    hist_str = "\n".join(
        f"  [{h['timestamp']}] {h['sender']}: {h['text']}" for h in history[-2:]
    ) or "  (none)"
    open_str = "\n".join(
        f"  [{pid}] owner={p['owner']} | action={p['action']} | due={p['due']}"
        for pid, p in open_promises.items()
    ) or "  (none)"
    return (
        f"=== CURRENT MESSAGE (analyze THIS message only) ===\n"
        f"msg_id: {msg['msg_id']} | source: {msg['source']} | timestamp: {msg['timestamp']}\n"
        f"sender: {msg['sender']} | recipients: {msg['recipients']}\n"
        f"subject: {msg['subject']} | attachments: {msg['attachments']}\n"
        f"text: {msg['text']}\n\n"
        f"=== PRIOR CONTEXT (reference only, do NOT extract promises from here) ===\n{hist_str}\n\n"
        f"=== OPEN PROMISES (for 'updates' ONLY, NEVER copy into 'promises') ===\n{open_str}"
    )


def _safe_parse(raw_text: str) -> MessageAnalysis:
    try:
        return MessageAnalysis.model_validate_json(raw_text)
    except Exception:
        # Fallback: extract JSON block if wrapped in markdown fences
        try:
            start = raw_text.find("{")
            end = raw_text.rfind("}") + 1
            if start != -1 and end > start:
                return MessageAnalysis.model_validate_json(raw_text[start:end])
        except Exception:
            pass
    return MessageAnalysis()


class OllamaBackend:
    name = "Local (qwen2.5:3b CPU)"
    cost_in_per_m = 0.0
    cost_out_per_m = 0.0

    def __init__(self, model: str = "qwen2.5:3b"):
        self.model = model

    def predict(self, msg: dict, history: list, open_promises: dict):
        user_prompt = build_user_prompt(msg, history, open_promises)
        t0 = time.perf_counter()
        try:
            resp = requests.post(
                "http://localhost:11434/api/chat",
                json={
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                    ],
                    "format": "json",
                    "stream": False,
                    "options": {"temperature": 0, "num_predict": 512},
                },
                timeout=240,
            )
            latency = time.perf_counter() - t0
            resp.raise_for_status()
            data = resp.json()
            parsed = _safe_parse(data["message"]["content"])
            in_tok = data.get("prompt_eval_count", 0)
            out_tok = data.get("eval_count", 0)
            return parsed, latency, in_tok, out_tok
        except requests.exceptions.ReadTimeout:
            latency = time.perf_counter() - t0
            print(f"  [TIMEOUT] {msg['msg_id']} exceeded 240s, skipping.")
            return MessageAnalysis(), latency, 0, 0


class GroqBackend:
    name = "Cloud (gpt-oss-120b Groq)"
    cost_in_per_m = 0.15   # $0.15 / 1M input tokens
    cost_out_per_m = 0.60  # $0.60 / 1M output tokens

    def __init__(self, model: str = "openai/gpt-oss-120b"):
        self.model = model
        self.client = OpenAI(
            api_key=os.getenv("GROQ_API_KEY"),
            base_url="https://api.groq.com/openai/v1",
        )

    def predict(self, msg: dict, history: list, open_promises: dict):
        user_prompt = build_user_prompt(msg, history, open_promises)
        for attempt in range(4):
            try:
                t0 = time.perf_counter()
                resp = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                    ],
                    response_format={"type": "json_object"},
                    temperature=0,
                )
                latency = time.perf_counter() - t0
                content = resp.choices[0].message.content or "{}"
                parsed = _safe_parse(content)
                in_tok = resp.usage.prompt_tokens if resp.usage else 0
                out_tok = resp.usage.completion_tokens if resp.usage else 0
                time.sleep(2.1)  # stay comfortably under 30 RPM free limit
                return parsed, latency, in_tok, out_tok
            except Exception as e:
                if "429" in str(e) and attempt < 3:
                    wait = 10 * (attempt + 1)
                    print(f"  [Groq 429] Rate limited, sleeping {wait}s...")
                    time.sleep(wait)
                else:
                    raise