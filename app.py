import os
import base64
from pathlib import Path
import streamlit as st
import pandas as pd
from engine import build_client_features, load_data, CATEGORY_LABEL, AS_OF_DATE
from copilot import answer, explain_why, evidence_for, generate_brief, fmt_money, fmt_date
import llm_copilot

st.set_page_config(page_title="AI Account Manager Copilot", layout="wide", page_icon="\U0001F7E0")

CATEGORY_COLOR = {
    "HIGH_PRIORITY": "#e03131",
    "REVIEW": "#e8590c",
    "OPPORTUNITY": "#1971c2",
    "MONITOR": "#2f9e44",
}

def _logo_html():
    """Embed the real Capital.com logo if assets/capital_logo.* exists, else fall back
    to a styled text wordmark matching the brand (white text, amber dot)."""
    for ext in ("png", "jpg", "jpeg", "webp"):
        p = Path(f"assets/capital_logo.{ext}")
        if p.exists():
            b64 = base64.b64encode(p.read_bytes()).decode()
            mime = "jpeg" if ext == "jpg" else ext
            return f'<img src="data:image/{mime};base64,{b64}" alt="Capital.com" class="brand-logo">'
    return '<span class="wordmark">capital<span class="wordmark-dot">&nbsp;·&nbsp;</span>com</span>'

st.markdown("""
<style>
/* ---- dark glassmorphic base ------------------------------------------ */
[data-testid="stAppViewContainer"] {
    background:
        radial-gradient(ellipse 900px 500px at 85% 100%, rgba(240,135,44,0.22) 0%, rgba(240,135,44,0) 60%),
        radial-gradient(ellipse 700px 500px at 0% 100%, rgba(240,135,44,0.10) 0%, rgba(240,135,44,0) 55%),
        linear-gradient(180deg, #060606 0%, #0a0a0b 55%, #13100c 100%);
    background-attachment: fixed;
}
[data-testid="stHeader"] { background: transparent; }

[data-testid="stSidebar"] {
    background: rgba(18,18,20,0.55);
    backdrop-filter: blur(20px);
    -webkit-backdrop-filter: blur(20px);
    border-right: 1px solid rgba(255,255,255,0.08);
}

/* ---- hero / brand header ---------------------------------------------- */
.hero-card {
    background: linear-gradient(135deg, rgba(255,255,255,0.07), rgba(255,255,255,0.02));
    backdrop-filter: blur(24px);
    -webkit-backdrop-filter: blur(24px);
    border: 1px solid rgba(255,255,255,0.12);
    border-radius: 20px;
    padding: 26px 32px;
    margin-bottom: 18px;
    box-shadow: 0 8px 32px rgba(0,0,0,0.4);
}
.brand-logo { height: 34px; display:block; margin-bottom: 10px; }
.wordmark { font-size: 1.7rem; font-weight: 800; color: #ffffff; letter-spacing: -0.01em; display:block; margin-bottom: 6px; }
.wordmark-dot { color: #f0872c; }
.hero-title { font-size: 1.15rem; font-weight: 700; color: #f2f2f2; letter-spacing: 0.02em; margin-bottom: 6px; }
.hero-sub { color: #a8a8ad; font-size: 0.9rem; line-height: 1.4; }

/* ---- glass summary tiles ---------------------------------------------- */
.summary-tile {
    background: rgba(255,255,255,0.05);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid rgba(255,255,255,0.10);
    border-radius: 14px;
    padding: 14px;
    text-align: center;
    box-shadow: 0 4px 20px rgba(0,0,0,0.25);
}

/* ---- client cards: Streamlit only adds data-test-wrap on border=True containers */
[data-testid="stVerticalBlock"][data-test-wrap] {
    background: rgba(255,255,255,0.045) !important;
    backdrop-filter: blur(18px);
    -webkit-backdrop-filter: blur(18px);
    border: 1px solid rgba(255,255,255,0.10) !important;
    border-radius: 16px !important;
    box-shadow: 0 4px 24px rgba(0,0,0,0.3);
    transition: border-color 0.2s ease;
}
[data-testid="stVerticalBlock"][data-test-wrap]:hover { border-color: rgba(240,135,44,0.45) !important; }

/* ---- buttons, chat, pills ---------------------------------------------- */
.stButton>button {
    background: rgba(255,255,255,0.06);
    border: 1px solid rgba(255,255,255,0.16);
    backdrop-filter: blur(8px);
    border-radius: 10px;
}
.stButton>button:hover { border-color: #f0872c; color: #f0872c; }

[data-testid="stChatMessage"] {
    background: rgba(255,255,255,0.04);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 14px;
}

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

# ---- LLM provider setup (sidebar) ---------------------------------------
with st.sidebar:
    st.markdown("### Copilot (LLM) settings")
    provider = st.selectbox("Provider", ["Gemini", "Qwen (DashScope)"], index=0)

    if provider == "Gemini":
        default_key = os.environ.get("GEMINI_API_KEY", "")
        api_key = st.text_input("Gemini API key", value=default_key, type="password",
                                 help="Only kept in this browser session's memory. Never written to disk "
                                      "or the repo. Get a key at https://aistudio.google.com/apikey")
        model_name = st.text_input("Model", value="gemini-3.6-flash")
        region = None
    else:
        default_key = os.environ.get("DASHSCOPE_API_KEY", "")
        api_key = st.text_input("Qwen (DashScope) API key", value=default_key, type="password",
                                 help="Only kept in this browser session's memory. Never written to disk "
                                      "or the repo. Get a key from the Alibaba Cloud Model Studio console.")
        model_name = st.text_input("Model", value="qwen-plus")
        region = st.radio("Endpoint region", ["International", "China"], horizontal=True)

    if api_key:
        st.success(f"LLM Copilot active ({provider}).")
    else:
        st.warning("No API key set — Copilot will use the deterministic rule-based fallback "
                    "(still grounded in real data, just less flexible with phrasing).")

def get_chat():
    if not api_key:
        return None
    key_sig = (provider, api_key, model_name, region)
    if st.session_state.get("_llm_sig") != key_sig:
        try:
            if provider == "Gemini":
                client = llm_copilot.build_gemini_client(api_key)
                chat = llm_copilot.create_gemini_chat(client, model_name)
            else:
                base_url = llm_copilot.DASHSCOPE_CN_URL if region == "China" else llm_copilot.DASHSCOPE_INTL_URL
                client = llm_copilot.build_openai_compatible_client(api_key, base_url)
                chat = llm_copilot.OpenAICompatChat(client, model_name)
            # Keep a reference to the client alive in session_state for as long as the chat
            # is used - otherwise (Gemini especially) it can get garbage-collected and its
            # HTTP transport closes, breaking every send_message() after the first.
            st.session_state["_llm_client"] = client
            st.session_state["_llm_chat"] = chat
            st.session_state["_llm_sig"] = key_sig
        except Exception as e:
            st.session_state["_llm_chat"] = None
            st.session_state["_llm_error"] = str(e)
    return st.session_state.get("_llm_chat")

def ask_copilot(prompt_text, selected_client_id, am_filter):
    chat = get_chat()
    if chat is not None:
        try:
            return llm_copilot.ask(chat, prompt_text), None
        except Exception as e:
            fallback_text, table = answer(prompt_text, df, deposits, trades, sessions,
                                           selected_client_id=selected_client_id, am_filter=am_filter)
            return f"_({provider} call failed: {e}. Falling back to rule-based answer.)_\n\n{fallback_text}", table
    return answer(prompt_text, df, deposits, trades, sessions,
                  selected_client_id=selected_client_id, am_filter=am_filter)

st.markdown(f"""
<div class="hero-card">
    {_logo_html()}
    <div class="hero-title">AI ACCOUNT MANAGER COPILOT</div>
    <div class="hero-sub">Data as-of {AS_OF_DATE.date()} (reference date chosen from the latest reliable session
    log data; deposit/trade records after this date are excluded from recency calculations, but included in
    lifetime totals). {len(df)} clients tracked — this is the attention problem.</div>
</div>
""", unsafe_allow_html=True)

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
        st.markdown(f"""<div class="summary-tile" style="border-color:{CATEGORY_COLOR[cat]}55;">
        <div style="font-size:1.6rem;font-weight:700;color:{CATEGORY_COLOR[cat]};">{n}</div>
        <div style="font-size:0.85rem;color:#d0d0d5;">{CATEGORY_LABEL[cat]}</div>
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
