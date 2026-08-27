"""
Capital.com AI Account Manager Copilot - Deterministic data engine.

All numbers (deposit totals, trade counts, volumes, percentiles, recency,
activity change) are computed here from the raw CSVs. Nothing here is
AI-generated - this module is the single source of truth for facts.
The AI layer (copilot.py) only interprets / explains these numbers.
"""
import pandas as pd
import numpy as np
from datetime import datetime

AS_OF_DATE = pd.Timestamp("2025-12-31")
RECENT_WINDOW_DAYS = 30
CHANGE_WINDOW_DAYS = 60
DORMANCY_DAYS = 90
HIGH_PERCENTILE = 0.80

def load_data():
    clients = pd.read_csv("data/clients.csv")
    deposits = pd.read_csv("data/deposits.csv")
    sessions = pd.read_csv("data/sessions.csv")
    trades = pd.read_csv("data/trades.csv")
    instruments = pd.read_csv("data/instruments.csv")

    deposits["timestamp"] = pd.to_datetime(deposits["timestamp"])
    sessions["session_date"] = pd.to_datetime(sessions["session_date"])
    trades["open_timestamp"] = pd.to_datetime(trades["open_timestamp"])
    trades["close_timestamp"] = pd.to_datetime(trades["close_timestamp"])

    return clients, deposits, sessions, trades, instruments


def build_client_features(as_of=AS_OF_DATE):
    clients, deposits, sessions, trades, instruments = load_data()

    # Only records up to as_of count toward "recency" logic. Lifetime totals use everything.
    dep_hist = deposits[deposits["timestamp"] <= as_of]
    trd_hist = trades[trades["open_timestamp"] <= as_of]
    ses_hist = sessions[sessions["session_date"] <= as_of]

    rows = []
    for _, c in clients.iterrows():
        cid = c["client_id"]
        cd = dep_hist[dep_hist["client_id"] == cid]
        ct = trd_hist[trd_hist["client_id"] == cid]
        cs = ses_hist[ses_hist["client_id"] == cid]

        cd_ok = cd[cd["status"] == "PROCESSED"]
        cd_bad = cd[cd["status"] == "DECLINED"]

        total_deposits = cd_ok["amount_usd"].sum()
        num_deposits = len(cd_ok)
        largest_deposit = cd_ok["amount_usd"].max() if num_deposits else 0.0
        latest_dep_row = cd_ok.sort_values("timestamp").tail(1)
        latest_dep_date = latest_dep_row["timestamp"].iloc[0] if len(latest_dep_row) else pd.NaT
        latest_dep_amount = latest_dep_row["amount_usd"].iloc[0] if len(latest_dep_row) else 0.0

        declined_count = len(cd_bad)
        declined_recent_90 = len(cd_bad[cd_bad["timestamp"] > as_of - pd.Timedelta(days=90)])

        total_trades = len(ct)
        total_volume = ct["volume_usd"].sum()
        total_rpl = ct["rpl_usd"].sum()
        latest_trade_row = ct.sort_values("open_timestamp").tail(1)
        latest_trade_date = latest_trade_row["open_timestamp"].iloc[0] if len(latest_trade_row) else pd.NaT

        recent_trades = ct[ct["open_timestamp"] > as_of - pd.Timedelta(days=CHANGE_WINDOW_DAYS)]
        prior_trades = ct[(ct["open_timestamp"] <= as_of - pd.Timedelta(days=CHANGE_WINDOW_DAYS)) &
                           (ct["open_timestamp"] > as_of - pd.Timedelta(days=2 * CHANGE_WINDOW_DAYS))]
        recent_trade_count = len(recent_trades)
        prior_trade_count = len(prior_trades)
        recent_volume = recent_trades["volume_usd"].sum()
        prior_volume = prior_trades["volume_usd"].sum()

        trades_last_30 = ct[ct["open_timestamp"] > as_of - pd.Timedelta(days=RECENT_WINDOW_DAYS)]

        # last N closed trades for losing-streak context (not a priority driver, contextual only)
        last5 = ct.sort_values("open_timestamp").tail(5)
        losing_streak = len(last5) >= 3 and (last5["rpl_usd"] < 0).all()

        sessions_last_30 = cs[cs["session_date"] > as_of - pd.Timedelta(days=RECENT_WINDOW_DAYS)]
        latest_session_row = cs.sort_values("session_date").tail(1)
        latest_session_date = latest_session_row["session_date"].iloc[0] if len(latest_session_row) else pd.NaT
        sessions_no_trade_recent = sessions_last_30[sessions_last_30["traded_in_session"] == False]

        days_since_trade = (as_of - latest_trade_date).days if pd.notna(latest_trade_date) else None
        days_since_deposit = (as_of - latest_dep_date).days if pd.notna(latest_dep_date) else None
        days_since_session = (as_of - latest_session_date).days if pd.notna(latest_session_date) else None

        # recent deposit followed by no trade afterwards
        recent_deposit_no_trade = False
        if pd.notna(latest_dep_date) and days_since_deposit is not None and days_since_deposit <= RECENT_WINDOW_DAYS:
            trades_after_deposit = ct[ct["open_timestamp"] > latest_dep_date]
            recent_deposit_no_trade = len(trades_after_deposit) == 0

        rows.append({
            "client_id": cid,
            "country": c["country"], "license": c["license"], "region": c["region"],
            "signup_date": c["signup_date"], "kyc_status": c["kyc_status"],
            "account_type": c["account_type"], "account_manager_id": c["account_manager_id"],
            "preferred_platform": c["preferred_platform"],
            "verified": c["kyc_status"] == "VERIFIED",
            "has_am": pd.notna(c["account_manager_id"]),
            "total_deposits": total_deposits, "num_deposits": num_deposits,
            "largest_deposit": largest_deposit,
            "latest_deposit_date": latest_dep_date, "latest_deposit_amount": latest_dep_amount,
            "declined_count": declined_count, "declined_recent_90": declined_recent_90,
            "total_trades": total_trades, "total_volume": total_volume, "total_rpl": total_rpl,
            "latest_trade_date": latest_trade_date,
            "recent_trade_count": recent_trade_count, "prior_trade_count": prior_trade_count,
            "recent_volume": recent_volume, "prior_volume": prior_volume,
            "trades_last_30": len(trades_last_30),
            "losing_streak": losing_streak,
            "sessions_last_30": len(sessions_last_30),
            "latest_session_date": latest_session_date,
            "sessions_no_trade_recent": len(sessions_no_trade_recent),
            "days_since_trade": days_since_trade,
            "days_since_deposit": days_since_deposit,
            "days_since_session": days_since_session,
            "recent_deposit_no_trade": recent_deposit_no_trade,
        })

    df = pd.DataFrame(rows)

    # Percentiles computed only over the meaningful population: VERIFIED clients.
    verified = df[df["verified"]]
    dep_thresh = verified.loc[verified["total_deposits"] > 0, "total_deposits"].quantile(HIGH_PERCENTILE)
    vol_thresh = verified.loc[verified["total_volume"] > 0, "total_volume"].quantile(HIGH_PERCENTILE)
    trd_thresh = verified.loc[verified["total_trades"] > 0, "total_trades"].quantile(HIGH_PERCENTILE)

    df["deposit_percentile"] = df["total_deposits"].rank(pct=True)
    df["volume_percentile"] = df["total_volume"].rank(pct=True)
    df["dep_threshold"] = dep_thresh
    df["vol_threshold"] = vol_thresh
    df["trd_threshold"] = trd_thresh

    df["HIGH_FUNDING"] = df["verified"] & (df["total_deposits"] >= dep_thresh) & (df["total_deposits"] > 0)
    df["HIGH_TRADING_ACTIVITY"] = df["verified"] & ((df["total_volume"] >= vol_thresh) | (df["total_trades"] >= trd_thresh))

    df["ACTIVITY_DECLINE"] = (
        df["verified"] &
        (df["prior_trade_count"] >= 3) &
        (df["recent_trade_count"] <= df["prior_trade_count"] * 0.5)
    )

    df["RECENT_DEPOSIT_NO_TRADE"] = df["verified"] & df["recent_deposit_no_trade"]

    df["HIGH_ENGAGEMENT_NO_TRADING"] = (
        df["verified"] & (df["sessions_last_30"] >= 2) & (df["trades_last_30"] == 0)
    )

    df["UNASSIGNED_OPPORTUNITY"] = (
        df["verified"] & (~df["has_am"]) & (df["HIGH_FUNDING"] | df["HIGH_TRADING_ACTIVITY"])
    )

    df["REPEATED_DECLINE"] = df["declined_count"] >= 3

    # Dormancy threshold is data-driven: top quartile of inactivity gaps among
    # verified clients who have traded at least once (relative, not a fixed cutoff,
    # since trading cadence varies a lot across this population).
    traders_gap = df.loc[df["verified"] & (df["total_trades"] > 0), "days_since_trade"]
    dormancy_threshold = max(traders_gap.quantile(0.75), DORMANCY_DAYS) if len(traders_gap) else DORMANCY_DAYS
    df["dormancy_threshold_days"] = dormancy_threshold

    df["DORMANCY"] = (
        df["verified"] &
        (df["total_trades"] > 0) &
        df["days_since_trade"].apply(lambda d: d is not None and d >= dormancy_threshold)
    )

    def classify(row):
        reasons = []
        value_signal = row["HIGH_FUNDING"] or row["HIGH_TRADING_ACTIVITY"]
        concern_signal = row["ACTIVITY_DECLINE"] or row["RECENT_DEPOSIT_NO_TRADE"] or row["REPEATED_DECLINE"]

        if value_signal and concern_signal:
            cat = "HIGH_PRIORITY"
            if row["HIGH_FUNDING"]: reasons.append("HIGH_FUNDING")
            if row["HIGH_TRADING_ACTIVITY"]: reasons.append("HIGH_TRADING_ACTIVITY")
            if row["ACTIVITY_DECLINE"]: reasons.append("ACTIVITY_DECLINE")
            if row["RECENT_DEPOSIT_NO_TRADE"]: reasons.append("RECENT_DEPOSIT_NO_TRADE")
            if row["REPEATED_DECLINE"]: reasons.append("REPEATED_DECLINE")
            return cat, reasons

        if row["UNASSIGNED_OPPORTUNITY"]:
            cat = "OPPORTUNITY"
            reasons.append("UNASSIGNED_OPPORTUNITY")
            if row["HIGH_FUNDING"]: reasons.append("HIGH_FUNDING")
            if row["HIGH_TRADING_ACTIVITY"]: reasons.append("HIGH_TRADING_ACTIVITY")
            return cat, reasons

        if row["ACTIVITY_DECLINE"] or row["HIGH_ENGAGEMENT_NO_TRADING"] or row["DORMANCY"] or row["REPEATED_DECLINE"]:
            cat = "REVIEW"
            if row["ACTIVITY_DECLINE"]: reasons.append("ACTIVITY_DECLINE")
            if row["HIGH_ENGAGEMENT_NO_TRADING"]: reasons.append("HIGH_ENGAGEMENT_NO_TRADING")
            if row["DORMANCY"]: reasons.append("DORMANCY")
            if row["REPEATED_DECLINE"]: reasons.append("REPEATED_DECLINE")
            return cat, reasons

        return "MONITOR", ["NO_STRONG_SIGNAL"]

    results = df.apply(classify, axis=1)
    df["priority_category"] = results.apply(lambda x: x[0])
    df["reasons"] = results.apply(lambda x: x[1])

    return df


REASON_TEXT = {
    "HIGH_FUNDING": "High funding value (top 20% of successful deposits among verified clients)",
    "HIGH_TRADING_ACTIVITY": "High trading activity (top 20% of trading volume or trade count)",
    "ACTIVITY_DECLINE": "Trading activity has dropped significantly vs. the prior period",
    "RECENT_DEPOSIT_NO_TRADE": "Recent successful deposit with no trade since",
    "HIGH_ENGAGEMENT_NO_TRADING": "Still logging in / active on platform but not trading recently",
    "UNASSIGNED_OPPORTUNITY": "No account manager currently assigned",
    "REPEATED_DECLINE": "Repeated declined deposit attempts",
    "DORMANCY": "No trading activity for an extended period",
    "NO_STRONG_SIGNAL": "No strong attention signal detected",
}

CATEGORY_LABEL = {
    "HIGH_PRIORITY": "\U0001F534 HIGH PRIORITY",
    "REVIEW": "\U0001F7E0 REVIEW / RETENTION",
    "OPPORTUNITY": "\U0001F535 OPPORTUNITY",
    "MONITOR": "\U0001F7E2 MONITOR",
}
