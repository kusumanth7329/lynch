import streamlit as st
import pandas as pd
import plotly.express as px
import numpy as np
from backtest import BacktestConfig, run_long_short_backtest
from datetime import date
import time

# RAG Pipeline (Part I)
from rag_pipeline import answer_conversational, _retrieve_relevant_qa

# Financial data & clustering (Part II)
from financial_data import (
    load_tickers,
    get_financial_df,
    get_kmeans_results,
    RATIO_DESCRIPTIONS  
)

# Page Config
st.set_page_config(
    page_title="Peter Lynch Investment Assistant",
    page_icon="💹",
    layout="wide",
)

st.title("💹 Peter Lynch Investment Assistant")
st.caption(
    "Chat about Peter Lynch’s philosophy, inspect fundamentals, and see a simple "
    "value–quality long/short recommendation based on K-Means clustering."
)

# -------------------------------------------------------------------
# Session state: chat history
# -------------------------------------------------------------------
if "chat_history" not in st.session_state:
    # Start with LynchBot intro message
    st.session_state.chat_history = [
        {
            "role": "assistant",
            "text": (
                "Hi, I’m **LynchBot**, your Peter Lynch–style investment assistant. "
                "I only use our curated Q&A dataset about Peter Lynch’s philosophy, "
                "so everything I say is grounded in that data. What would you like to discuss?"
            ),
        }
    ]

# -------------------------------------------------------------------
# Sidebar – Portfolio selection
# -------------------------------------------------------------------
st.sidebar.header("Stock Universe")

# Default = Dow Jones tickers
default_dow = load_tickers()

# Keep track of extra tickers the user adds
if "extra_tickers" not in st.session_state:
    st.session_state.extra_tickers = []

# Keep track of what is currently selected in the multiselect
if "selected_tickers" not in st.session_state:
    st.session_state.selected_tickers = default_dow.copy()

# Input box to add new ticker
new_ticker = st.sidebar.text_input("Add a custom ticker (e.g. TSLA):")

# Button to add ticker to universe + selection
if st.sidebar.button("➕ Add ticker"):
    t = new_ticker.strip().upper()
    if t:
        # Add to extra universe if not already there
        if t not in default_dow and t not in st.session_state.extra_tickers:
            st.session_state.extra_tickers.append(t)
        # Also auto-select it in the portfolio
        if t not in st.session_state.selected_tickers:
            st.session_state.selected_tickers.append(t)

# Build universe: Dow + extra tickers
all_choices = sorted(set(default_dow + st.session_state.extra_tickers))

# Multiselect bound to session_state
selected_tickers = st.sidebar.multiselect(
    "Selected portfolio:",
    options=all_choices,
    key="selected_tickers",  
    default=st.session_state.selected_tickers,
    help="Dow Jones constituents are pre-selected. You can uncheck any of them "
         "and add new tickers above.",
)

if not selected_tickers:
    st.sidebar.warning("Please select at least one ticker to analyze.")
    st.stop()

st.sidebar.markdown("**Current universe:**")
st.sidebar.write(", ".join(selected_tickers))

# -------------------------------------------------------------------
# Main layout – Tabs
# -------------------------------------------------------------------
tab_chat, tab_fundamentals, tab_clusters, tab_backtest = st.tabs(
    [
        "💬 Chat-Bot",
        "📊 Financial Ratios Dashboard",
        "📈 Value–Quality Clusters",
        "🔁 Strategy Backtest",
    ]
)

# -------------------------------------------------------------------
# TAB 1 — Conversational LynchBot
# -------------------------------------------------------------------
with tab_chat:
    st.subheader("Conversational Peter Lynch Bot")

    top_col, reset_col = st.columns([4, 1])
    with top_col:
        st.caption("Ask follow-up questions — LynchBot remembers the conversation.")
    with reset_col:
        if st.button("🔄 Reset Chat"):
            st.session_state.chat_history = [
                {
                    "role": "assistant",
                    "text": (
                        "Hi, I’m **LynchBot**, your Peter Lynch–style investment assistant. "
                        "I only use our curated Q&A dataset about Peter Lynch’s philosophy, "
                        "so everything I say is grounded in that data. What would you like to discuss?"
                    ),
                }
            ]
            st.rerun()

    # Show chat history
    for msg in st.session_state.chat_history:
        if msg["role"] == "user":
            st.markdown(f"**You:** {msg['text']}")
        else:
            st.markdown(f"**LynchBot:** {msg['text']}")

    st.markdown("---")

    # Input for new message
    user_input = st.text_input(
        "Type your question or follow-up:",
        placeholder="e.g. How would Peter Lynch think about buying a beaten-down stock?",
        key="chat_input",
    )

    send_col, _ = st.columns([1, 4])
    with send_col:
        send_clicked = st.button("Send")

    if send_clicked and user_input.strip():
        user_text = user_input.strip()
        user_text_lower = user_text.lower()

        # Goodbye / reset commands
        reset_commands = ["goodbye", "bye", "reset", "clear", "start over", "new conversation", "restart"]

        if user_text_lower in reset_commands:
            # Optional: clear RAG session state if you implemented clear_session
            try:
                from rag_pipeline import clear_session
                clear_session("streamlit_chat")
            except ImportError:
                pass

            st.session_state.chat_history = [
                {
                    "role": "assistant",
                    "text": (
                        "Conversation reset! Hi, I'm **LynchBot**, your Peter Lynch–style investment assistant. "
                        "I only use our curated Q&A dataset about Peter Lynch's philosophy, "
                        "so everything I say is grounded in that data. What would you like to discuss?"
                    ),
                }
            ]
            st.success("👋 Goodbye! Starting fresh conversation...")
            time.sleep(1)
            st.rerun()

        else:
            # 1) Append user message to history
            st.session_state.chat_history.append({"role": "user", "text": user_text})

            # 2) Get LynchBot reply using multi-turn RAG (session_id managed inside rag_pipeline)
            with st.spinner("LynchBot is thinking..."):
                reply = answer_conversational(user_text, session_id="streamlit_chat")

            # 3) Append bot reply to history
            st.session_state.chat_history.append({"role": "assistant", "text": reply})

            # 4) Typing animation for the latest reply
            st.markdown("**You:** " + user_text)
            placeholder = st.empty()
            displayed = ""
            for ch in reply:
                displayed += ch
                placeholder.markdown(f"**LynchBot:** {displayed}▌")
                time.sleep(0.01)
            placeholder.markdown(f"**LynchBot:** {reply}")

    st.markdown("---")

    # Optional: show retrieved Q&A context for last user message
    if st.session_state.chat_history and any(m["role"] == "user" for m in st.session_state.chat_history):
        last_user_msg = [m["text"] for m in st.session_state.chat_history if m["role"] == "user"][-1]

        with st.expander("🔎 Show supporting Q&A snippets for the last question"):
            raw = _retrieve_relevant_qa(last_user_msg.strip(), top_k=5)

            # Handle both possible return types:
            # - (results, cache_hit)
            # - results
            if isinstance(raw, tuple):
                retrieved = raw[0]
            else:
                retrieved = raw

            if not retrieved:
                st.write("No relevant Q&A snippets found in the dataset.")
            else:
                for i, item in enumerate(retrieved, start=1):
                    st.markdown(f"**Snippet {i}:**")
                    st.markdown(f"> **Q:** {item['question']}")
                    st.markdown(f"> **A:** {item['answer']}")

    with st.expander("ℹ️ Quick primer on key financial ratios"):
        for col, desc in RATIO_DESCRIPTIONS.items():
            st.markdown(f"- **{col}** – {desc}")

# -------------------------------------------------------------------
# TAB 2 — Financial Ratios Dashboard
# -------------------------------------------------------------------
with tab_fundamentals:
    st.subheader("Fundamental snapshot of selected stocks")

    with st.spinner("Loading financial data from Yahoo Finance..."):
        fin_df = get_financial_df(selected_tickers)

    if fin_df.empty:
        st.error("Could not load financial data.")
    else:
        st.dataframe(
            fin_df.style.format(
                {
                    "price": "{:,.2f}",
                    "pe_ratio": "{:,.2f}",
                    "pb_ratio": "{:,.2f}",
                    "roe": "{:.2%}",
                    "profit_margin": "{:.2%}",
                    "debt_to_equity": "{:,.2f}",
                    "dividend_yield": "{:.2%}",
                    "value_score": "{:,.3f}",
                    "quality_score": "{:,.3f}",
                }
            ),
            width="stretch",
        )

        metric = st.selectbox(
            "Sort by metric:",
            options=[
                "price",
                "pe_ratio",
                "pb_ratio",
                "roe",
                "profit_margin",
                "debt_to_equity",
                "dividend_yield",
                "value_score",
                "quality_score",
            ],
            index=0,
        )
        top_n = st.slider("Show top N stocks:", 5, len(fin_df), 10)

        sorted_df = fin_df.sort_values(metric, ascending=False).head(top_n)
        st.table(sorted_df[[metric]])

# -------------------------------------------------------------------
# TAB 3 — Clusters
# -------------------------------------------------------------------
with tab_clusters:
    st.subheader("K-Means value–quality clusters & long/short ideas")

    with st.spinner("Running K-Means clustering..."):
        fin_df, cluster_df, long_list, short_list = get_kmeans_results(selected_tickers)

    if cluster_df.empty:
        st.error("No data available to cluster.")
    else:
        fig = px.scatter(
            cluster_df.reset_index(),
            x="value_score",
            y="quality_score",
            color="cluster",
            text="ticker",
            title="Value vs. Quality — K-Means Clusters",
        )
        fig.update_traces(textposition="top center")
        st.plotly_chart(fig, key="cluster_chart", width="stretch")

        col_long, col_short = st.columns(2)
        with col_long:
            st.markdown("### ✅ Long candidates")
            for t in long_list:
                st.markdown(f"- **{t}**")

        with col_short:
            st.markdown("### ⚠️ Short candidates")
            for t in short_list:
                st.markdown(f"- **{t}**")

        st.dataframe(cluster_df, width="stretch")
# Enhanced TAB 4 — Strategy Backtest
# -------------------------------------------------------------------
# TAB 4 — Strategy Backtest (Enhanced)
# -------------------------------------------------------------------
with tab_backtest:
    st.subheader("Backtest a simple Peter Lynch–style long/short strategy")

    st.markdown(
        "This backtest uses the same stock universe you selected in the sidebar. "
        "Long and short lists are initialized from the K-Means clusters, but you "
        "can override them below."
    )

    if not selected_tickers:
        st.warning("Please select at least one ticker in the sidebar.")
    else:
        # 1) Get fundamentals & K-Means suggestions (cached under the hood)
        with st.spinner("Preparing data and cluster-based suggestions..."):
            fin_df_bt, cluster_df_bt, long_suggested, short_suggested = get_kmeans_results(
                selected_tickers
            )

        if fin_df_bt.empty:
            st.error(
                "Could not load financial data for the selected tickers. "
                "Check your internet connection or ticker symbols."
            )
        else:
            # --- Configuration controls ---
            st.markdown("### ⚙️ Backtest configuration")

            col_dates, col_params = st.columns(2)

            with col_dates:
                start_d = st.date_input("Start date", value=date(2015, 1, 1))
                end_d = st.date_input("End date", value=date.today())

            with col_params:
                weighting = st.selectbox(
                    "Weighting scheme",
                    options=["equal", "value"],
                    index=0,
                    help='"equal" = equal-weighted positions, "value" = weighted by value_score.',
                )
                rebalance_freq = st.selectbox(
                    "Rebalance frequency",
                    options=["monthly", "weekly", "daily"],
                    index=0,
                )
                tcost_bps = st.slider(
                    "Transaction cost (bps per rebalance)",
                    min_value=0,
                    max_value=50,
                    value=10,
                    step=1,
                )

                benchmark = st.selectbox(
                    "Benchmark",
                    options=["^GSPC (S&P 500)", "DIA (Dow Jones)", "QQQ (Nasdaq 100)", "None"],
                    index=0,
                )

                if benchmark.startswith("^GSPC"):
                    benchmark_symbol = "^GSPC"
                elif benchmark.startswith("DIA"):
                    benchmark_symbol = "DIA"
                elif benchmark.startswith("QQQ"):
                    benchmark_symbol = "QQQ"
                else:
                    benchmark_symbol = None


            st.markdown("### 📌 Long & short lists")

            all_for_lists = sorted(set(fin_df_bt.index.tolist()))

            long_default = long_suggested if long_suggested else []
            short_default = short_suggested if short_suggested else []

            col_long_bt, col_short_bt = st.columns(2)

            with col_long_bt:
                long_list_bt = st.multiselect(
                    "Long tickers",
                    options=all_for_lists,
                    default=long_default,
                )

            with col_short_bt:
                short_list_bt = st.multiselect(
                    "Short tickers",
                    options=all_for_lists,
                    default=short_default,
                )

            st.markdown(
                "You can clear or edit these lists. Leaving one side empty will "
                "turn this into a purely long-only or short-only backtest."
            )

            run_bt = st.button("🚀 Run backtest")

            if run_bt:
                if not long_list_bt and not short_list_bt:
                    st.error("Please select at least one long or short ticker.")
                else:
                    config = BacktestConfig(
                        tickers=selected_tickers,
                        long_list=long_list_bt,
                        short_list=short_list_bt,
                        start_date=str(start_d),
                        end_date=str(end_d),
                        weighting=weighting,
                        rebalance_freq=rebalance_freq,
                        transaction_cost_bps=float(tcost_bps),
                        benchmark=benchmark,
                    )

                    with st.spinner("Running backtest engine..."):
                        try:
                            bt_result = run_long_short_backtest(config, fin_df_bt)
                        except Exception as e:
                            st.error(f"Backtest failed: {e}")
                            bt_result = None

                    if bt_result is not None:
                        st.markdown("### 📊 Performance overview")

                        metrics = bt_result.metrics or {}

                        total_ret = float(metrics.get("total_return", 0.0))
                        cagr = float(metrics.get("CAGR", 0.0))
                        max_dd = float(metrics.get("max_drawdown", 0.0))
                        sharpe = float(metrics.get("Sharpe_ratio", 0.0))
                        win_rate = float(metrics.get("win_rate", 0.0))

                        col1, col2, col3, col4, col5 = st.columns(5)

                        with col1:
                            st.metric("Total Return", f"{total_ret * 100:,.1f}%")

                        with col2:
                            st.metric("CAGR", f"{cagr * 100:,.1f}%")

                        with col3:
                            st.metric("Max Drawdown", f"{max_dd * 100:,.1f}%")

                        with col4:
                            st.metric("Sharpe Ratio", f"{sharpe:,.2f}")

                        with col5:
                            st.metric("Win Rate", f"{win_rate:,.1f}%")

                        # Outperformance vs benchmark
                        if (
                            bt_result.benchmark_equity is not None
                            and len(bt_result.benchmark_equity) > 0
                        ):
                            bench_total_ret = float(
                                bt_result.benchmark_equity.iloc[-1] - 1.0
                            )
                            outperf = (total_ret - bench_total_ret) * 100.0
                            st.metric(
                                "Outperformance vs Benchmark", f"{outperf:+.1f}%"
                            )

                        st.markdown("#### 🧠 Lynch-style interpretation")

                        if not metrics:
                            st.info(
                                "No metrics available – please check your inputs or backtest configuration."
                            )
                        else:
                            # Simple rules of thumb – tweak thresholds freely
                            if (
                                total_ret > 1.0
                                and cagr > 0.15
                                and win_rate > 55
                                and max_dd > -0.40
                            ):
                                st.success(
                                    "Lynch would probably smile at this: strong compounding, "
                                    "decent win rate, and drawdowns that are painful but not fatal. "
                                    "This looks like a solid growth-at-a-reasonable-price style strategy."
                                )
                            elif total_ret > 0.0 and win_rate >= 50 and max_dd > -0.50:
                                st.info(
                                    "The strategy makes money and beats a coin flip, but it’s not "
                                    "obviously a tenbagger factory yet. Lynch would likely keep it, "
                                    "but continue refining stocks with clean balance sheets, PEG < 1, "
                                    "and simple stories."
                                )
                            elif total_ret > 0.0:
                                st.warning(
                                    "You’re positive overall, but either drawdowns are deep or the "
                                    "win rate is low. Lynch would dig into each loser and ask whether "
                                    "the earnings story was really predictable or if the thesis "
                                    "depended too much on macro noise."
                                )
                            else:
                                st.error(
                                    "This backtest loses money. Lynch’s view would be that the market "
                                    "is rarely the problem – the thesis is. He’d go back to the "
                                    "fundamentals, rethink the story for each position, and look for "
                                    "simpler, profitable businesses he actually understands."
                                )

                        # Equity curve vs benchmark
                        st.markdown("### 📈 Equity curve")

                        eq_df = pd.DataFrame({"Strategy": bt_result.portfolio_equity})
                        if (
                            bt_result.benchmark_equity is not None
                            and not bt_result.benchmark_equity.empty
                        ):
                            eq_df["Benchmark"] = bt_result.benchmark_equity

                        st.line_chart(eq_df)

                        # Drawdown chart
                        st.markdown("### 📉 Drawdown (strategy only)")
                        equity = bt_result.portfolio_equity
                        running_max = equity.cummax()
                        drawdown = equity / running_max - 1.0
                        st.area_chart(drawdown)

                        # Latest portfolio weights
                        st.markdown("### 🧺 Latest portfolio weights")

                        if bt_result.weights is not None and not bt_result.weights.empty:
                            latest_weights = bt_result.weights.iloc[-1]

                            # Drop tiny positions for readability
                            latest_weights = latest_weights[latest_weights.abs() > 1e-4]

                            if latest_weights.empty:
                                st.write("No active positions at the end of the backtest.")
                            else:
                                # Turn into a clean DataFrame: Ticker, Weight
                                weights_df = (
                                    latest_weights
                                    .rename_axis("Ticker")           # index name
                                    .reset_index(name="Weight")      # column name
                                )

                                # Use Ticker as index so Streamlit uses it as x-axis labels
                                st.bar_chart(weights_df.set_index("Ticker"))
                        else:
                            st.write("No weight information available.")
