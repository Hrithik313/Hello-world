import os
import streamlit as st
import pandas as pd
from engine import build_client_features, load_data, CATEGORY_LABEL, AS_OF_DATE
from copilot import answer, explain_why, evidence_for, generate_brief, fmt_money, fmt_date
import llm_copilot

st.set_page_config(page_title="AI Account Manager Copilot", layout="wide")

CATEGORY_COLOR = {
    "HIGH_PRIORITY": "#e03131",
    "REVIEW": "#e8590c",
    "OPPORTUNITY": "#1971c2",
    "MONITOR": "#2f9e44",
}

st.markdown("""
<style>
.big-header {font-size: 1.7rem; font-weight: 700; margin-bottom:0;}
.sub-header {color: #888; margin-top:0; font-size:0.95rem;}
.client-card {border:1px solid #333; border-radius:10px; padding:10px 14px; margin-bottom:8px;}
.pill {display:inline-block; padding:2px 10px; border-radius:12px; color:white; font-weight:600; font-size:0.8rem;}
</style>
""", unsafe_allow_html=True)

@st.cache_data
def get_data():
    df = build_client_features()
    clients, deposits, sessions, trades, instruments = load_data()
    return df, deposits, sessions, trades, instruments

df, deposits, sessions, trades, instruments = get_data()
llm_copilot.configure_data(df, deposits, trades, sessions)

# ---- Gemini setup (sidebar) --------------------------------------------
with st.sidebar:
    st.markdown("### Copilot (Gemini) settings")
    default_key = os.environ.get("GEMINI_API_KEY", "")
    gemini_key = st.text_input("Gemini API key", value=default_key, type="password",
                                help="Only kept in this browser session's memory. Never written to disk "
                                     "or the repo. Get a key at https://aistudio.google.com/apikey")
    gemini_model = st.text_input("Model", value="gemini-2.5-flash")
    if gemini_key:
        st.success("LLM Copilot active (Gemini function calling).")
    else:
        st.warning("No API key set — Copilot will use the deterministic rule-based fallback "
                    "(still grounded in real data, just less flexible with phrasing).")

def get_chat():
    if not gemini_key:
        return None
    key_sig = (gemini_key, gemini_model)
    if st.session_state.get("_gemini_sig") != key_sig:
        try:
            client = llm_copilot.build_client(gemini_key)
            # Keep a reference to the client alive in session_state for as long as the chat
            # is used - otherwise it gets garbage-collected and its HTTP transport closes,
            # breaking every send_message() after the first.
            st.session_state["_gemini_client"] = client
            st.session_state["_gemini_chat"] = llm_copilot.create_chat(client, gemini_model)
            st.session_state["_gemini_sig"] = key_sig
        except Exception as e:
            st.session_state["_gemini_chat"] = None
            st.session_state["_gemini_error"] = str(e)
    return st.session_state.get("_gemini_chat")

def ask_copilot(prompt_text, selected_client_id, am_filter):
    chat = get_chat()
    if chat is not None:
        try:
            return llm_copilot.ask(chat, prompt_text), None
        except Exception as e:
            fallback_text, table = answer(prompt_text, df, deposits, trades, sessions,
                                           selected_client_id=selected_client_id, am_filter=am_filter)
            return f"_(Gemini call failed: {e}. Falling back to rule-based answer.)_\n\n{fallback_text}", table
    return answer(prompt_text, df, deposits, trades, sessions,
                  selected_client_id=selected_client_id, am_filter=am_filter)

st.markdown('<p class="big-header">CAPITAL.COM &nbsp;|&nbsp; AI Account Manager Copilot</p>', unsafe_allow_html=True)
st.markdown(f'<p class="sub-header">Data as-of {AS_OF_DATE.date()} (reference date chosen from the latest reliable '
            f'session log data; deposit/trade records after this date are excluded from recency calculations, but '
            f'included in lifetime totals). {len(df)} clients tracked — this is the attention problem.</p>',
            unsafe_allow_html=True)

if "selected_client" not in st.session_state:
    st.session_state.selected_client = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# ---- Controls ----------------------------------------------------------
am_list = ["All"] + sorted(df["account_manager_id"].dropna().unique().tolist())
c1, c2 = st.columns([1, 3])
with c1:
    selected_am = st.selectbox("Account Manager:", am_list, index=0)

scope = df if selected_am == "All" else df[df["account_manager_id"] == selected_am]

# ---- Summary counts ------------------------------------------------------
counts = scope["priority_category"].value_counts()
cols = st.columns(4)
cat_order = ["HIGH_PRIORITY", "REVIEW", "OPPORTUNITY", "MONITOR"]
if "category_filter" not in st.session_state:
    st.session_state.category_filter = "All"

for col, cat in zip(cols, cat_order):
    with col:
        n = int(counts.get(cat, 0))
        st.markdown(f"""<div style="border:1px solid {CATEGORY_COLOR[cat]}; border-radius:10px; padding:10px; text-align:center;">
        <div style="font-size:1.6rem;font-weight:700;color:{CATEGORY_COLOR[cat]};">{n}</div>
        <div style="font-size:0.85rem;">{CATEGORY_LABEL[cat]}</div>
        </div>""", unsafe_allow_html=True)

cat_filter = st.radio("Filter queue:", ["All"] + cat_order, horizontal=True, index=0,
                       format_func=lambda x: "All" if x == "All" else CATEGORY_LABEL[x])

queue = scope if cat_filter == "All" else scope[scope["priority_category"] == cat_filter]
queue = queue.sort_values(
    by=["priority_category", "total_deposits"],
    key=lambda s: s.map({"HIGH_PRIORITY": 0, "REVIEW": 1, "OPPORTUNITY": 2, "MONITOR": 3}) if s.name == "priority_category" else s,
    ascending=[True, False]
)

left, right = st.columns([1.3, 1])

with left:
    st.subheader(f"Priority Queue ({len(queue)} clients)")
    for _, row in queue.head(40).iterrows():
        cid = row["client_id"]
        with st.container(border=True):
            top1, top2 = st.columns([3, 1])
            with top1:
                st.markdown(f"**CLIENT {cid}** &nbsp; <span class='pill' style='background:{CATEGORY_COLOR[row['priority_category']]}'>{CATEGORY_LABEL[row['priority_category']]}</span>", unsafe_allow_html=True)
                st.caption(f"{row['account_type']} · {row['region']} · AM: {row['account_manager_id'] if row['has_am'] else 'Unassigned'}")
            with top2:
                if st.button("Investigate", key=f"inv_{cid}"):
                    st.session_state.selected_client = cid
                    st.rerun()

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Deposits", fmt_money(row["total_deposits"]))
            m2.metric("Trades", int(row["total_trades"]))
            m3.metric("Sessions (30d)", int(row["sessions_last_30"]))
            m4.metric("Since last trade", f"{row['days_since_trade']}d" if row["days_since_trade"] is not None else "—")
            st.caption("Why surfaced: " + "; ".join(row["reasons"]))

with right:
    st.subheader("Client Investigation")
    cid = st.session_state.selected_client
    if cid is None:
        st.info("Click **Investigate** on a client to see full detail, or ask the Copilot below.")
    else:
        row = df[df["client_id"] == cid].iloc[0]
        st.markdown(f"### CLIENT {cid}  <span class='pill' style='background:{CATEGORY_COLOR[row['priority_category']]}'>{CATEGORY_LABEL[row['priority_category']]}</span>", unsafe_allow_html=True)

        tabs = st.tabs(["Overview", "Funding", "Trading", "Engagement", "Signals", "Evidence"])
        with tabs[0]:
            st.write(f"**Account type:** {row['account_type']}")
            st.write(f"**Country / Region:** {row['country']} / {row['region']}")
            st.write(f"**License:** {row['license']}")
            st.write(f"**KYC status:** {row['kyc_status']}")
            st.write(f"**Assigned AM:** {row['account_manager_id'] if row['has_am'] else 'None'}")
            st.write(f"**Preferred platform:** {row['preferred_platform']}")
            st.write(f"**Signup date:** {row['signup_date']}")
        with tabs[1]:
            st.write(f"**Total successful deposits:** {fmt_money(row['total_deposits'])}")
            st.write(f"**Largest deposit:** {fmt_money(row['largest_deposit'])}")
            st.write(f"**Latest successful deposit:** {fmt_money(row['latest_deposit_amount'])} on {fmt_date(row['latest_deposit_date'])}")
            st.write(f"**Number of successful deposits:** {row['num_deposits']}")
            st.write(f"**Declined deposits:** {row['declined_count']} ({row['declined_recent_90']} in last 90 days)")
        with tabs[2]:
            st.write(f"**Number of trades:** {row['total_trades']}")
            st.write(f"**Total trading volume:** {fmt_money(row['total_volume'])}")
            st.write(f"**Total realised P&L:** {fmt_money(row['total_rpl'])}")
            st.write(f"**Latest trade:** {fmt_date(row['latest_trade_date'])}")
            st.write(f"**Recent (60d) vs prior (60d) trades:** {row['recent_trade_count']} vs {row['prior_trade_count']}")
            if row["losing_streak"]:
                st.warning("Recent losing streak observed in last trades (context only, not predictive).")
        with tabs[3]:
            st.write(f"**Sessions in last 30 days:** {row['sessions_last_30']}")
            st.write(f"**Last seen on platform:** {fmt_date(row['latest_session_date'])}")
            st.write(f"**Sessions with no trade (last 30d):** {row['sessions_no_trade_recent']}")
        with tabs[4]:
            st.markdown(explain_why(row))
        with tabs[5]:
            st.markdown(evidence_for(row, deposits, trades, sessions))

        b1, b2 = st.columns(2)
        with b1:
            if st.button("PREPARE BRIEF", key=f"brief_{cid}"):
                st.session_state.chat_history.append(("user", f"Prepare a 30-second brief for client {cid}."))
                text, table = ask_copilot(f"Prepare a 30-second brief for client {cid}.", cid, selected_am)
                st.session_state.chat_history.append(("assistant", text))
                st.rerun()
        with b2:
            if st.button("WHY?", key=f"why_{cid}"):
                st.session_state.chat_history.append(("user", f"Why is client {cid} high priority?"))
                text, table = ask_copilot(f"Why is client {cid} classified as {row['priority_category']}?", cid, selected_am)
                st.session_state.chat_history.append(("assistant", text))
                st.rerun()

st.divider()
st.subheader("Copilot")
st.caption("Ask things like: \"Show me high-deposit clients who haven't traded recently\", \"Which clients should I look at first today?\", or select a client above and ask \"Why is this client high priority?\"")

for role, msg in st.session_state.chat_history[-12:]:
    with st.chat_message(role):
        if isinstance(msg, pd.DataFrame):
            st.dataframe(msg[["client_id", "priority_category", "total_deposits", "total_trades",
                               "sessions_last_30", "days_since_trade", "account_manager_id", "reasons"]],
                         use_container_width=True)
        else:
            st.markdown(msg)

prompt = st.chat_input("Ask the Copilot...")
if prompt:
    st.session_state.chat_history.append(("user", prompt))
    text, table = ask_copilot(prompt, st.session_state.selected_client, selected_am)
    st.session_state.chat_history.append(("assistant", text))
    if table is not None:
        st.session_state.chat_history.append(("assistant", table))
    st.rerun()
