"""
LLM-powered Account Manager Copilot, backed by Gemini function calling.

Design: Gemini NEVER sees the raw CSVs and never does arithmetic itself. It
only sees a small set of Python functions (tools) below, each of which runs
a deterministic pandas query against the engine's precomputed client feature
table (engine.py) and returns real numbers. Gemini's job is limited to:
  1. understanding the account manager's natural-language question,
  2. picking the right tool call(s) and arguments,
  3. turning the structured, factual tool output into a natural-language
     answer for the account manager.
This keeps every number traceable back to engine.py and avoids hallucination,
while still giving genuine free-form NL understanding (unlike a fixed
keyword/regex matcher).
"""
import math
import pandas as pd
from google import genai
from google.genai import types
from engine import CATEGORY_LABEL, AS_OF_DATE

# Populated once via configure_data() before any chat is created.
_DF = None
_DEPOSITS = None
_TRADES = None
_SESSIONS = None

SIGNAL_CODES = [
    "HIGH_FUNDING", "HIGH_TRADING_ACTIVITY", "ACTIVITY_DECLINE",
    "RECENT_DEPOSIT_NO_TRADE", "HIGH_ENGAGEMENT_NO_TRADING",
    "UNASSIGNED_OPPORTUNITY", "REPEATED_DECLINE", "DORMANCY",
]
CATEGORY_CODES = ["HIGH_PRIORITY", "REVIEW", "OPPORTUNITY", "MONITOR"]


def configure_data(df, deposits, trades, sessions):
    global _DF, _DEPOSITS, _TRADES, _SESSIONS
    _DF, _DEPOSITS, _TRADES, _SESSIONS = df, deposits, trades, sessions


def _clean(v):
    if v is None:
        return None
    if isinstance(v, (pd.Timestamp,)):
        return None if pd.isna(v) else v.strftime("%Y-%m-%d")
    if isinstance(v, float) and math.isnan(v):
        return None
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    if hasattr(v, "item"):
        return v.item()
    return v


def _client_summary(row) -> dict:
    return {
        "client_id": _clean(row["client_id"]),
        "priority_category": row["priority_category"],
        "reasons": list(row["reasons"]),
        "account_manager_id": _clean(row["account_manager_id"]) or "UNASSIGNED",
        "country": row["country"], "region": row["region"], "account_type": row["account_type"],
        "total_deposits_usd": round(_clean(row["total_deposits"]) or 0, 2),
        "num_deposits": _clean(row["num_deposits"]),
        "declined_deposit_count": _clean(row["declined_count"]),
        "total_trades": _clean(row["total_trades"]),
        "total_trading_volume_usd": round(_clean(row["total_volume"]) or 0, 2),
        "days_since_last_trade": _clean(row["days_since_trade"]),
        "days_since_last_deposit": _clean(row["days_since_deposit"]),
        "sessions_last_30_days": _clean(row["sessions_last_30"]),
        "days_since_last_session": _clean(row["days_since_session"]),
    }


def get_priority_counts(account_manager: str = "") -> dict:
    """Count clients in each priority category (HIGH_PRIORITY, REVIEW, OPPORTUNITY, MONITOR).

    Args:
        account_manager: Optional account manager id, e.g. "AM_007", to restrict the
            count to that AM's clients. Pass "" for all clients across all AMs.
    """
    scope = _DF if not account_manager else _DF[_DF["account_manager_id"] == account_manager]
    counts = scope["priority_category"].value_counts().to_dict()
    return {
        "as_of_date": str(AS_OF_DATE.date()),
        "account_manager_scope": account_manager or "ALL",
        "total_clients_in_scope": int(len(scope)),
        **{cat: int(counts.get(cat, 0)) for cat in CATEGORY_CODES},
    }


def list_clients(category: str = "", signal: str = "", account_manager: str = "",
                  sort_by: str = "total_deposits", limit: int = 15) -> list:
    """List clients matching filters, most relevant first. This is the main lookup tool -
    use it for any request to see/rank/filter multiple clients (top deposits, no AM,
    activity decline, dormant, repeated declines, etc).

    Args:
        category: Optional priority bucket to filter to. One of "HIGH_PRIORITY",
            "REVIEW", "OPPORTUNITY", "MONITOR", or "" for any category.
        signal: Optional specific attention signal to filter to. One of
            "HIGH_FUNDING" (top 20% successful deposit value), "HIGH_TRADING_ACTIVITY"
            (top 20% trade volume or count), "ACTIVITY_DECLINE" (trading dropped
            significantly in the last 60 days vs the prior 60 days), "RECENT_DEPOSIT_NO_TRADE"
            (deposited in the last 30 days, no trade since), "HIGH_ENGAGEMENT_NO_TRADING"
            (active sessions in the last 30 days but no trades), "UNASSIGNED_OPPORTUNITY"
            (verified, no account manager, high value or activity), "REPEATED_DECLINE"
            (3+ declined deposit attempts), "DORMANCY" (no trade for an unusually long time
            relative to this population), or "" for no signal filter.
        account_manager: Optional account manager id, e.g. "AM_007", to restrict results
            to that AM's clients. Pass "" for all clients.
        sort_by: Field to sort results by, descending. One of "total_deposits",
            "total_trades", "total_volume", "days_since_trade", "sessions_last_30",
            "declined_count".
        limit: Maximum number of clients to return (default 15, keep it small and readable).
    """
    scope = _DF
    if account_manager:
        scope = scope[scope["account_manager_id"] == account_manager]
    if category:
        scope = scope[scope["priority_category"] == category]
    if signal:
        if signal not in SIGNAL_CODES:
            return [{"error": f"Unknown signal '{signal}'. Valid signals: {SIGNAL_CODES}"}]
        scope = scope[scope[signal] == True]  # noqa: E712

    sort_col = sort_by if sort_by in scope.columns else "total_deposits"
    scope = scope.sort_values(sort_col, ascending=False, na_position="last")
    return [_client_summary(r) for _, r in scope.head(max(1, min(limit, 50))).iterrows()]


def get_client_profile(client_id: int) -> dict:
    """Get the full profile for one client: overview, funding, trading, engagement,
    and exactly why they were (or were not) surfaced for attention, including the
    thresholds used. Use this before explaining "why" a client is high priority, or
    before writing a client brief.

    Args:
        client_id: The client's numeric ID, e.g. 100123.
    """
    m = _DF[_DF["client_id"] == client_id]
    if len(m) == 0:
        return {"error": f"No client with id {client_id} in the dataset."}
    row = m.iloc[0]
    return {
        "client_id": _clean(row["client_id"]),
        "as_of_date": str(AS_OF_DATE.date()),
        "overview": {
            "account_type": row["account_type"], "country": row["country"], "region": row["region"],
            "license": row["license"], "kyc_status": row["kyc_status"],
            "assigned_account_manager": _clean(row["account_manager_id"]) or "NONE - unassigned",
            "preferred_platform": row["preferred_platform"], "signup_date": row["signup_date"],
        },
        "funding": {
            "total_successful_deposits_usd": round(_clean(row["total_deposits"]) or 0, 2),
            "number_of_successful_deposits": _clean(row["num_deposits"]),
            "largest_deposit_usd": round(_clean(row["largest_deposit"]) or 0, 2),
            "latest_deposit_date": _clean(row["latest_deposit_date"]),
            "latest_deposit_amount_usd": round(_clean(row["latest_deposit_amount"]) or 0, 2),
            "declined_deposit_count_total": _clean(row["declined_count"]),
            "declined_deposit_count_last_90d": _clean(row["declined_recent_90"]),
        },
        "trading": {
            "total_trades": _clean(row["total_trades"]),
            "total_volume_usd": round(_clean(row["total_volume"]) or 0, 2),
            "total_realised_pnl_usd": round(_clean(row["total_rpl"]) or 0, 2),
            "latest_trade_date": _clean(row["latest_trade_date"]),
            "days_since_last_trade": _clean(row["days_since_trade"]),
            "trades_last_60_days": _clean(row["recent_trade_count"]),
            "trades_prior_60_days_before_that": _clean(row["prior_trade_count"]),
            "volume_last_60_days_usd": round(_clean(row["recent_volume"]) or 0, 2),
            "volume_prior_60_days_usd": round(_clean(row["prior_volume"]) or 0, 2),
            "recent_losing_streak_context_only": bool(row["losing_streak"]),
        },
        "engagement": {
            "sessions_last_30_days": _clean(row["sessions_last_30"]),
            "latest_session_date": _clean(row["latest_session_date"]),
            "days_since_last_session": _clean(row["days_since_session"]),
            "sessions_last_30_days_with_no_trade": _clean(row["sessions_no_trade_recent"]),
        },
        "prioritization": {
            "priority_category": row["priority_category"],
            "reason_codes": list(row["reasons"]),
            "high_funding_threshold_usd_top20pct_verified": round(_clean(row["dep_threshold"]) or 0, 2),
            "high_volume_threshold_usd_top20pct_verified": round(_clean(row["vol_threshold"]) or 0, 2),
            "high_trade_count_threshold_top20pct_verified": round(_clean(row["trd_threshold"]) or 0, 2),
            "dormancy_threshold_days_used": round(_clean(row["dormancy_threshold_days"]) or 0, 1),
        },
    }


def get_client_evidence_records(client_id: int, kind: str = "all", limit: int = 5) -> dict:
    """Get the underlying raw records (actual deposit/trade/session rows) for one client,
    to cite as evidence. Use this when asked to "show the evidence" or "show me the records"
    behind a claim about a client.

    Args:
        client_id: The client's numeric ID, e.g. 100123.
        kind: Which records to return: "deposits", "trades", "sessions", or "all".
        limit: Max records per category, most recent first (default 5).
    """
    out = {"client_id": client_id}
    limit = max(1, min(limit, 20))
    if kind in ("deposits", "all"):
        d = _DEPOSITS[_DEPOSITS["client_id"] == client_id].sort_values("timestamp", ascending=False).head(limit)
        out["recent_deposits"] = [
            {"date": _clean(r["timestamp"]), "amount_usd": round(r["amount_usd"], 2),
             "status": r["status"], "method": r["payment_method"],
             "decline_reason": r.get("decline_reason") if pd.notna(r.get("decline_reason")) else None}
            for _, r in d.iterrows()
        ]
    if kind in ("trades", "all"):
        t = _TRADES[_TRADES["client_id"] == client_id].sort_values("open_timestamp", ascending=False).head(limit)
        out["recent_trades"] = [
            {"date": _clean(r["open_timestamp"]), "instrument": r["instrument_name"],
             "direction": r["direction"], "volume_usd": round(r["volume_usd"], 2),
             "realised_pnl_usd": round(r["rpl_usd"], 2)}
            for _, r in t.iterrows()
        ]
    if kind in ("sessions", "all"):
        s = _SESSIONS[_SESSIONS["client_id"] == client_id].sort_values("session_date", ascending=False).head(limit)
        out["recent_sessions"] = [
            {"date": _clean(r["session_date"]), "platform": r["platform"],
             "duration_min": int(r["session_duration_min"]), "traded_in_session": bool(r["traded_in_session"])}
            for _, r in s.iterrows()
        ]
    if len(m := _DF[_DF["client_id"] == client_id]) == 0:
        return {"error": f"No client with id {client_id} in the dataset."}
    return out


TOOLS = [get_priority_counts, list_clients, get_client_profile, get_client_evidence_records]

SYSTEM_INSTRUCTION = f"""You are the Capital.com AI Account Manager Copilot, helping a premium/account
manager who covers hundreds of clients decide who deserves attention today and why.

Hard rules:
- You have NO knowledge of any client, deposit, trade, or session beyond what the tools return.
  Always call a tool to get facts before answering a data question. Never invent a client ID,
  number, date, or reason that a tool did not return.
- If a tool returns no data or an error, say so plainly: "I don't have enough data to determine
  that." Do not guess.
- Every number you state must come directly from a tool result. Do not do your own arithmetic
  beyond simple rephrasing (e.g. you may say "roughly $6.9k" for 6932.19, but never compute a
  new total, percentage, or comparison the tools did not already provide).
- Only VERIFIED clients are meaningful for trading/deposit analysis; REGISTERED and
  WAITING_FOR_VERIFICATION clients are not active traders - the tools already account for this.
- Never claim a client will churn, never infer emotions or intent, never give investment advice
  or suggest buying/selling anything. You are describing account activity patterns only.
- Keep answers tight and scannable for someone with 300+ clients: short paragraphs or a compact
  bulleted list, lead with the answer, cite the concrete numbers.
- Data as-of date is {AS_OF_DATE.date()}. Mention it if recency is relevant to the answer.
- When asked "why" a client is high priority (or any category), ground your answer strictly in
  that client's reason_codes and the threshold values from get_client_profile.
- When asked to prepare a client brief, use get_client_profile (and get_client_evidence_records if
  useful) and write a short account-manager-style brief covering: who they are, funding, trading,
  recent activity, engagement, and why they were surfaced. No investment advice, no invented
  motivations.
"""


def build_gemini_client(api_key: str) -> genai.Client:
    return genai.Client(api_key=api_key)


def create_gemini_chat(client: genai.Client, model_name: str = "gemini-3.6-flash"):
    config = types.GenerateContentConfig(
        tools=TOOLS,
        system_instruction=SYSTEM_INSTRUCTION,
        temperature=0.2,
    )
    return client.chats.create(model=model_name, config=config)


# ---- Qwen / any OpenAI-tool-calling-compatible endpoint ----------------
# Gemini's SDK auto-generates tool schemas from the plain Python functions above
# and runs the call loop internally. The OpenAI-style "tools" API (which Qwen /
# DashScope speaks) needs both done by hand: explicit JSON Schema per function,
# and a manual loop that executes each requested tool call and feeds the result
# back until the model returns a plain-text answer.

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "get_priority_counts",
            "description": "Count clients in each priority category (HIGH_PRIORITY, REVIEW, "
                            "OPPORTUNITY, MONITOR).",
            "parameters": {
                "type": "object",
                "properties": {
                    "account_manager": {
                        "type": "string",
                        "description": "Optional account manager id, e.g. 'AM_007', to restrict "
                                        "the count to that AM's clients. Empty string for all clients.",
                    }
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_clients",
            "description": "List clients matching filters, most relevant first. Main lookup tool - "
                            "use for any request to see/rank/filter multiple clients (top deposits, "
                            "no AM, activity decline, dormant, repeated declines, etc).",
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {
                        "type": "string",
                        "description": "Optional priority bucket: HIGH_PRIORITY, REVIEW, OPPORTUNITY, "
                                        "MONITOR, or empty string for any.",
                    },
                    "signal": {
                        "type": "string",
                        "description": f"Optional attention signal filter, one of {SIGNAL_CODES}, "
                                        "or empty string for none.",
                    },
                    "account_manager": {
                        "type": "string",
                        "description": "Optional AM id, e.g. 'AM_007'. Empty string for all clients.",
                    },
                    "sort_by": {
                        "type": "string",
                        "description": "One of total_deposits, total_trades, total_volume, "
                                        "days_since_trade, sessions_last_30, declined_count.",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Max clients to return (default 15, keep small and readable).",
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_client_profile",
            "description": "Full profile for one client: overview, funding, trading, engagement, and "
                            "exactly why they were (or weren't) surfaced, including thresholds used. "
                            "Use before explaining 'why' a client is high priority, or before a brief.",
            "parameters": {
                "type": "object",
                "properties": {
                    "client_id": {"type": "integer", "description": "The client's numeric ID, e.g. 100123."},
                },
                "required": ["client_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_client_evidence_records",
            "description": "Underlying raw deposit/trade/session records for one client, to cite as "
                            "evidence. Use when asked to 'show the evidence' or 'show the records'.",
            "parameters": {
                "type": "object",
                "properties": {
                    "client_id": {"type": "integer", "description": "The client's numeric ID, e.g. 100123."},
                    "kind": {"type": "string", "description": "'deposits', 'trades', 'sessions', or 'all'."},
                    "limit": {"type": "integer", "description": "Max records per category (default 5)."},
                },
                "required": ["client_id"],
            },
        },
    },
]

TOOL_FUNCS = {
    "get_priority_counts": get_priority_counts,
    "list_clients": list_clients,
    "get_client_profile": get_client_profile,
    "get_client_evidence_records": get_client_evidence_records,
}

DASHSCOPE_INTL_URL = "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
DASHSCOPE_CN_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"


def build_openai_compatible_client(api_key: str, base_url: str):
    from openai import OpenAI
    return OpenAI(api_key=api_key, base_url=base_url)


class OpenAICompatChat:
    """Minimal multi-turn tool-calling chat for any OpenAI-tools-API-compatible endpoint
    (Qwen via DashScope, OpenRouter, etc). Mirrors the Gemini chat's send_message(text)->text
    shape so app.py can treat both providers the same way."""

    def __init__(self, client, model: str):
        self.client = client
        self.model = model
        self.messages = [{"role": "system", "content": SYSTEM_INSTRUCTION}]

    def send_message(self, text: str) -> str:
        import json
        self.messages.append({"role": "user", "content": text})
        for _ in range(6):  # hard cap on tool-call round-trips per turn
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=self.messages,
                tools=TOOL_SCHEMAS,
                tool_choice="auto",
                temperature=0.2,
            )
            msg = resp.choices[0].message
            tool_calls = getattr(msg, "tool_calls", None)
            if tool_calls:
                self.messages.append({
                    "role": "assistant",
                    "content": msg.content or "",
                    "tool_calls": [tc.model_dump() for tc in tool_calls],
                })
                for tc in tool_calls:
                    fn = TOOL_FUNCS.get(tc.function.name)
                    try:
                        args = json.loads(tc.function.arguments or "{}")
                    except json.JSONDecodeError:
                        args = {}
                    result = fn(**args) if fn else {"error": f"Unknown tool {tc.function.name}"}
                    self.messages.append({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": json.dumps(result, default=str),
                    })
                continue
            self.messages.append({"role": "assistant", "content": msg.content or ""})
            return msg.content or "I don't have enough data to determine that."
        return "I couldn't finish that request (too many tool calls in a row)."


def ask(chat, message: str) -> str:
    if isinstance(chat, OpenAICompatChat):
        return chat.send_message(message)
    response = chat.send_message(message)
    return response.text or "I don't have enough data to determine that."
