"""
Rule-based Account Manager Copilot.

Deliberately NOT a free-form LLM call: user questions are matched to a small
set of known intents (deposit ranking, activity decline, no-AM opportunity,
etc.), each of which runs a deterministic pandas query against the engine's
client feature table. The "AI" layer only templates the explanation text -
every number it states comes straight from the dataframe. This keeps every
answer traceable to real data with zero hallucination risk, and it needs no
API key / network call, which matters a lot for a live demo.
"""
import re
import pandas as pd
from engine import REASON_TEXT, CATEGORY_LABEL, AS_OF_DATE

def fmt_money(x):
    if pd.isna(x):
        return "$0"
    return f"${x:,.0f}"

def fmt_date(d):
    if pd.isna(d):
        return "never"
    return pd.Timestamp(d).strftime("%Y-%m-%d")

def find_client_mentions(text):
    ids = re.findall(r"\b(100\d{3}|\d{6})\b", text)
    return [int(i) for i in ids]

def explain_why(row):
    lines = [f"**Why client {row['client_id']} surfaced as {CATEGORY_LABEL[row['priority_category']]}:**", ""]
    for i, r in enumerate(row["reasons"], 1):
        lines.append(f"{i}. {REASON_TEXT.get(r, r)}")
    return "\n".join(lines)

def evidence_for(row, deposits, trades, sessions):
    cid = row["client_id"]
    lines = [f"**Evidence for client {cid}** (as of {AS_OF_DATE.date()})", ""]

    if "HIGH_FUNDING" in row["reasons"]:
        lines.append(f"- **High funding:** total successful deposits = {fmt_money(row['total_deposits'])}, "
                      f"which is at/above the top-20% threshold for verified clients "
                      f"({fmt_money(row['dep_threshold'])}).")
    if "HIGH_TRADING_ACTIVITY" in row["reasons"]:
        lines.append(f"- **High trading activity:** {row['total_trades']} trades, "
                      f"{fmt_money(row['total_volume'])} total volume "
                      f"(top-20% volume threshold: {fmt_money(row['vol_threshold'])}, "
                      f"top-20% trade-count threshold: {row['trd_threshold']:.0f}).")
    if "ACTIVITY_DECLINE" in row["reasons"]:
        lines.append(f"- **Activity decline:** {row['recent_trade_count']} trades in the most recent "
                      f"60-day window vs {row['prior_trade_count']} trades in the prior 60-day window "
                      f"(recent volume {fmt_money(row['recent_volume'])} vs prior {fmt_money(row['prior_volume'])}).")
    if "RECENT_DEPOSIT_NO_TRADE" in row["reasons"]:
        lines.append(f"- **Recent deposit, no trade since:** deposited {fmt_money(row['latest_deposit_amount'])} "
                      f"on {fmt_date(row['latest_deposit_date'])}, no trade opened after that date.")
    if "HIGH_ENGAGEMENT_NO_TRADING" in row["reasons"]:
        lines.append(f"- **Engaged but not trading:** {row['sessions_last_30']} platform sessions in the last 30 days, "
                      f"{row['trades_last_30']} trades in the same window.")
    if "UNASSIGNED_OPPORTUNITY" in row["reasons"]:
        lines.append(f"- **No AM assigned:** account_manager_id is empty for this verified client.")
    if "REPEATED_DECLINE" in row["reasons"]:
        cd = deposits[(deposits["client_id"] == cid) & (deposits["status"] == "DECLINED")]
        lines.append(f"- **Repeated declines:** {row['declined_count']} declined deposit attempts on record "
                      f"({row['declined_recent_90']} in the last 90 days).")
        for _, d in cd.tail(3).iterrows():
            lines.append(f"    - {fmt_date(d['timestamp'])}: {fmt_money(d['amount_usd'])} declined "
                          f"({d.get('decline_reason', 'n/a')})")
    if "DORMANCY" in row["reasons"]:
        lines.append(f"- **Dormancy:** last trade was {fmt_date(row['latest_trade_date'])} "
                      f"({row['days_since_trade']} days ago), beyond the {row['dormancy_threshold_days']:.0f}-day "
                      f"data-driven dormancy threshold for this client population.")
    if len(lines) == 2:
        lines.append("- No strong attention signal detected for this client.")
    return "\n".join(lines)

def generate_brief(row):
    region_txt = f"{row['account_type'].title()} client based in {row['country']} ({row['region']})."
    if row["total_deposits"] >= row["dep_threshold"]:
        funding_txt = f"High historical successful deposit value ({fmt_money(row['total_deposits'])} across {row['num_deposits']} deposits)."
    elif row["total_deposits"] > 0:
        funding_txt = f"Moderate historical deposit value ({fmt_money(row['total_deposits'])} across {row['num_deposits']} deposits)."
    else:
        funding_txt = "No successful deposits on record."

    if row["total_trades"] == 0:
        trading_txt = "No trading activity on record."
    elif row["total_volume"] >= row["vol_threshold"] or row["total_trades"] >= row["trd_threshold"]:
        trading_txt = f"Historically active trader — {row['total_trades']} trades, {fmt_money(row['total_volume'])} total volume."
    else:
        trading_txt = f"{row['total_trades']} trades on record, {fmt_money(row['total_volume'])} total volume."

    if row["ACTIVITY_DECLINE"]:
        recent_txt = f"Trading activity has recently decreased ({row['recent_trade_count']} trades in the last 60 days vs {row['prior_trade_count']} in the prior 60 days)."
    elif row["recent_deposit_no_trade"]:
        recent_txt = f"Deposited {fmt_money(row['latest_deposit_amount'])} on {fmt_date(row['latest_deposit_date'])}, with no trade since."
    elif row["total_trades"] > 0:
        recent_txt = f"Last trade opened on {fmt_date(row['latest_trade_date'])} ({row['days_since_trade']} days ago)."
    else:
        recent_txt = "No recent trading activity to report."

    if row["sessions_last_30"] > 0:
        engagement_txt = f"Client continues to access the platform ({row['sessions_last_30']} sessions in the last 30 days)."
    elif pd.notna(row["latest_session_date"]):
        engagement_txt = f"No sessions in the last 30 days; last seen on the platform {fmt_date(row['latest_session_date'])}."
    else:
        engagement_txt = "No session activity on record."

    reasons_txt = " + ".join(REASON_TEXT.get(r, r) for r in row["reasons"])
    am_txt = row["account_manager_id"] if row["has_am"] else "No account manager currently assigned"

    return (
        f"### CLIENT BRIEF — {row['client_id']}\n\n"
        f"**Who they are:** {region_txt}\n\n"
        f"**Funding:** {funding_txt}\n\n"
        f"**Trading:** {trading_txt}\n\n"
        f"**Recent activity:** {recent_txt}\n\n"
        f"**Engagement:** {engagement_txt}\n\n"
        f"**Assigned AM:** {am_txt}\n\n"
        f"**Why surfaced:** {reasons_txt}\n\n"
        f"*Prepared from data as of {AS_OF_DATE.date()}. No investment advice; not a prediction of future behaviour.*"
    )

# ---- Intent handling -------------------------------------------------

def answer(query, df, deposits, trades, sessions, selected_client_id=None, am_filter=None):
    q = query.lower().strip()
    scope = df if am_filter in (None, "All") else df[df["account_manager_id"] == am_filter]
    mentioned = find_client_mentions(query)
    target_id = mentioned[0] if mentioned else selected_client_id

    def client_row(cid):
        m = df[df["client_id"] == cid]
        return m.iloc[0] if len(m) else None

    # follow-up about a specific client
    if any(k in q for k in ["why is this client", "why is client", "why did this client", "why this client", "why priority"]) or (q.strip() == "why" or q.strip().startswith("why?")):
        if target_id is None:
            return "Select a client first, then ask why they surfaced.", None
        row = client_row(target_id)
        if row is None:
            return f"I don't have a client {target_id} in the data.", None
        return explain_why(row), None

    if "evidence" in q:
        if target_id is None:
            return "Select a client first, then ask for the evidence.", None
        row = client_row(target_id)
        if row is None:
            return f"I don't have a client {target_id} in the data.", None
        return evidence_for(row, deposits, trades, sessions), None

    if "brief" in q or "prepare me" in q:
        if target_id is None:
            return "Select a client first, then ask me to prepare a brief.", None
        row = client_row(target_id)
        if row is None:
            return f"I don't have a client {target_id} in the data.", None
        return generate_brief(row), None

    if "look at first" in q or "look at today" in q or ("priority" in q and "today" in q):
        top = scope[scope["priority_category"] == "HIGH_PRIORITY"].sort_values("total_deposits", ascending=False).head(10)
        if len(top) == 0:
            return "No HIGH_PRIORITY clients in this scope right now.", None
        return f"Top {len(top)} clients to look at first (HIGH_PRIORITY, ranked by deposit value):", top

    if ("high" in q and "deposit" in q and ("no trad" in q or "haven't traded" in q or "not traded" in q or "hasn't traded" in q)) or "deposited a large amount but haven't traded" in q:
        res = scope[(scope["HIGH_FUNDING"]) & (scope["recent_deposit_no_trade"] | (scope["total_trades"] == 0))].sort_values("total_deposits", ascending=False)
        return f"{len(res)} high-deposit clients who haven't traded recently:", res

    if "declin" in q and ("deposit" in q or "fail" in q):
        res = scope[scope["REPEATED_DECLINE"]].sort_values("declined_count", ascending=False)
        return f"{len(res)} clients with repeated declined deposits:", res

    if ("trading activity" in q and ("drop" in q or "decreas" in q or "declin" in q or "down" in q)) or ("activity" in q and "dropped" in q):
        res = scope[scope["ACTIVITY_DECLINE"]].sort_values("prior_trade_count", ascending=False)
        return f"{len(res)} clients whose trading activity has dropped:", res

    if ("no account manager" in q or "no am" in q or "unassigned" in q) and ("high" in q or "activity" in q or True):
        res = scope[scope["UNASSIGNED_OPPORTUNITY"]].sort_values("total_deposits", ascending=False)
        return f"{len(res)} high-activity/high-value verified clients with no account manager:", res

    if "logging in" in q or ("still" in q and "trading" in q) or "not trading" in q:
        res = scope[scope["HIGH_ENGAGEMENT_NO_TRADING"]].sort_values("sessions_last_30", ascending=False)
        return f"{len(res)} clients still logging in but not trading recently:", res

    if "highest-deposit" in q or "highest deposit" in q or ("high" in q and "deposit" in q) or "top deposit" in q:
        res = scope[scope["verified"]].sort_values("total_deposits", ascending=False).head(15)
        return "Top clients by successful deposit value:", res

    if "dormant" in q or "dormancy" in q:
        res = scope[scope["DORMANCY"]].sort_values("days_since_trade", ascending=False)
        return f"{len(res)} dormant verified clients (inactive beyond the data-driven threshold):", res

    return ("I don't have enough data to determine that. Try one of: \"Show me my highest-deposit clients\", "
            "\"Show me high-deposit clients who haven't traded recently\", \"Show me clients whose trading activity "
            "has dropped\", \"Show me high-activity clients with no account manager\", \"Show me clients still "
            "logging in but not trading\", \"Show me clients with repeated declined deposits\", \"Which clients "
            "should I look at first today?\", or select a client and ask \"Why is this client high priority?\""), None
