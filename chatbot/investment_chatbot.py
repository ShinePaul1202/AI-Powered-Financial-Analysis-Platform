"""
Basic Investment Chatbot (template chatbot)

A small, separate Streamlit chatbot that
  1. shows a short database summary of a stock   ("Tell me about TSLA")
  2. answers general questions with Llama 3.2    ("What is RSI?")

It uses no Spark, makes no forecasts and draws no charts. For forecasts use the
advanced chatbot (chatbot/ai_prediction_chatbot.py).

HOW IT WORKS
- get_response() returns a dictionary {intent, text}. It does NOT need Streamlit,
  so it can be tested alone. The Streamlit screen is only in main() at the bottom.
- A message that names a stock and asks to show/tell about it gets the database
  summary directly (no Llama call). Everything else goes to Llama 3.2 through
  Ollama, with the stock's latest figures as context when a stock is named.

HONEST LIMITS
- Llama 3.2 (3B) can be imprecise. It has no live market data.
- This is an educational project, not financial advice.

Usage: streamlit run chatbot/investment_chatbot.py --server.port 8503
"""

import inspect
import os
import re
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.config import OLLAMA_HOST, OLLAMA_MODEL, DEFAULT_TICKERS
from sql_interface.database_manager import DatabaseManager

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
LLM_MAX_TOKENS = 250             # limit on the length of a Llama answer
LLM_TEMPERATURE = 0.3
PORT = 8503                      # run command in the docstring uses this port

SUPPORTED_TICKERS = [t.upper() for t in DEFAULT_TICKERS]
COMPANY_NAMES = {
    "apple": "AAPL", "microsoft": "MSFT", "google": "GOOGL",
    "alphabet": "GOOGL", "amazon": "AMZN", "tesla": "TSLA",
}

SUMMARY_PATTERN = re.compile(
    r"\b(show|data|tell me about|latest|summary|overview|how is|how has)\b", re.IGNORECASE)
FORECAST_PATTERN = re.compile(
    r"\b(predict\w*|forecast\w*|projection\w*|future price|next\s+\d+\s+days?)\b",
    re.IGNORECASE)

SYSTEM_PROMPT = (
    "You are the assistant of a student project that analyses five US stocks "
    "(AAPL, MSFT, GOOGL, AMZN, TSLA). Explain finance, statistics and machine "
    "learning concepts in plain, simple language, in at most four short sentences. "
    "You have no live market data. Use only the figures given in the context below, "
    "if there are any, and never invent prices, returns or forecasts. "
    "Never tell the user to buy, sell or hold a stock, and never say whether a stock "
    "is a good or bad investment. If asked, say in one sentence that this project is "
    "educational and cannot give investment advice. After that sentence you may state "
    "the latest figures from the context as plain numbers, or explain in general what "
    "an indicator measures. Do not say what a figure means for the future of this "
    "particular stock, and do not call any figure good, bad, bullish or bearish. "
    "If you do not know, say so."
    "Avoid predictions about future stock movements, even when explaining "
    "indicators. Explain indicators only in general terms. "
    "When refusing investment advice, use only one short refusal sentence, "
    "then provide relevant neutral figures if available. "
)


class InvestmentChatbot:
    """Basic database + Llama chatbot. get_response() does not need Streamlit."""

    def __init__(self, db=None):
        self.db = db or DatabaseManager()

    # ------------------------------------------------------------- helpers
    @staticmethod
    def _find_ticker(message):
        """First stock named in the message (by symbol or company name), or None."""
        text = message.lower()
        hits = []
        for ticker in SUPPORTED_TICKERS:
            match = re.search(rf"\b{ticker.lower()}\b", text)
            if match:
                hits.append((match.start(), ticker))
        for name, ticker in COMPANY_NAMES.items():
            if ticker in SUPPORTED_TICKERS:
                match = re.search(rf"\b{name}\b", text)
                if match:
                    hits.append((match.start(), ticker))
        return min(hits)[1] if hits else None

    @staticmethod
    def _rsi_zone(rsi):
        if rsi > 70:
            return "above 70, the overbought zone"
        if rsi < 30:
            return "below 30, the oversold zone"
        return "between 30 and 70, the neutral zone"

    # ------------------------------------------------------------- database
    def get_stock_summary(self, ticker):
        """Short text with the latest figures of one stock, or None if there is no data."""
        df = self.db.get_stock_data(ticker, 1)
        if df.empty:
            return None
        r = df.iloc[-1]
        return (
            f"**{ticker}: latest figures ({r['date']})**\n\n"
            f"- Close: ${r['close']:,.2f}\n"
            f"- RSI: {r['rsi']:.1f}, {self._rsi_zone(float(r['rsi']))}\n"
            f"- Moving averages: MA_7 ${r['ma_7']:,.2f}, MA_30 ${r['ma_30']:,.2f}, "
            f"MA_90 ${r['ma_90']:,.2f}\n\n"
            "These values come from the processed project dataset. Educational only."
        )

    # ------------------------------------------------------------------ LLM
    @staticmethod
    def _make_ollama_client(ollama):
        """
        Create the Ollama client for OLLAMA_HOST.
        The installed client (0.1.0) takes 'base_url'; newer versions take 'host'.
        """
        parameters = inspect.signature(ollama.Client.__init__).parameters
        argument = "host" if "host" in parameters else "base_url"
        return ollama.Client(**{argument: OLLAMA_HOST})

    def _ask_llm(self, messages):
        """Ask Llama 3.2 through Ollama. Returns the answer or an error text."""
        try:
            import ollama
        except ImportError:
            return "The 'ollama' Python package is not installed in this environment."

        try:
            client = self._make_ollama_client(ollama)
        except Exception as exc:
            return ("I could not set up the Ollama Python client. This is a problem with the "
                    f"library or the code, not with Docker. ({type(exc).__name__}: {str(exc)[:200]})")

        try:
            response = client.chat(
                model=OLLAMA_MODEL, messages=messages,
                options={"num_predict": LLM_MAX_TOKENS, "temperature": LLM_TEMPERATURE},
            )
            return response["message"]["content"].strip()
        except Exception as exc:
            name = type(exc).__name__
            if hasattr(ollama, "ResponseError") and isinstance(exc, ollama.ResponseError):
                return (f"Ollama returned an error: {str(exc)[:200]}. If the model is missing, "
                        f"run: docker exec ollama ollama pull {OLLAMA_MODEL}")
            lowered = name.lower()
            if (isinstance(exc, (ConnectionError, TimeoutError))
                    or "connect" in lowered or "timeout" in lowered):
                return ("The language model cannot be reached at "
                        f"{OLLAMA_HOST}. Start it with `docker start ollama` and try again. "
                        f"(Technical detail: {name}: {str(exc)[:150]})")
            return ("Something unexpected went wrong while asking the language model. "
                    f"({name}: {str(exc)[:200]})")

    def ask(self, message, ticker=None):
        """Ask Llama a question. If a stock is named, its latest figures are given as context."""
        context = ""
        if ticker:
            df = self.db.get_stock_data(ticker, 1)
            if not df.empty:
                r = df.iloc[-1]
                context = (
                    f"\n\nContext from the project database for {ticker} (latest day {r['date']}): "
                    f"close {r['close']:.2f} USD, RSI {r['rsi']:.1f}, MA_7 {r['ma_7']:.2f}, "
                    f"MA_30 {r['ma_30']:.2f}, MA_90 {r['ma_90']:.2f}, 30-day price volatility "
                    f"(std of close) {r['volatility']:.2f}, daily return {r['daily_return']:.2%}, "
                    f"30-day Sharpe ratio (not annualised) {r['sharpe_ratio']:.3f}."
                )
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT + context},
            {"role": "user", "content": message},
        ]
        return self._ask_llm(messages)

    # ------------------------------------------------------------- response
    def get_response(self, message):
        """
        Main entry point (no Streamlit needed).
        Returns {intent, text}; intent is 'data', 'chat', 'info', 'empty' or 'error'.
        """
        message = (message or "").strip()
        if not message:
            return {"intent": "empty",
                    "text": "Please type a question, for example: 'Tell me about TSLA' "
                            "or 'What is RSI?'."}
        try:
            ticker = self._find_ticker(message)
            if FORECAST_PATTERN.search(message):
                return {"intent": "info",
                        "text": "This basic chatbot does not make forecasts. Forecasts are in the "
                                "advanced chatbot (chatbot/ai_prediction_chatbot.py, port 8502)."}
            if ticker and SUMMARY_PATTERN.search(message):
                summary = self.get_stock_summary(ticker)
                if summary is None:
                    return {"intent": "data",
                            "text": f"I found no data for {ticker} in the database. "
                                    "Run the database setup first."}
                return {"intent": "data", "text": summary}
            return {"intent": "chat", "text": self.ask(message, ticker)}
        except Exception as exc:
            return {"intent": "error",
                    "text": f"Sorry, I could not complete that request. "
                            f"({type(exc).__name__}: {str(exc)[:300]})"}


# ----------------------------------------------------------------------------
# Streamlit screen (only used when you run the file with streamlit)
# ----------------------------------------------------------------------------
def _escape_dollars(text):
    """Streamlit treats $...$ as maths, so dollar signs must be escaped."""
    return text.replace("$", "\\$")


def main():
    import streamlit as st

    st.set_page_config(page_title="Basic Investment Chatbot", layout="centered")

    @st.cache_resource(show_spinner=False)
    def get_bot():
        return InvestmentChatbot()

    bot = get_bot()

    def clear_chat():
        """Runs when the Clear chat button is clicked, before the page is redrawn."""
        st.session_state.messages = []

    st.title("Basic Investment Chatbot")
    st.caption("Educational project. Not financial advice. Answers from a small language "
               "model can be imprecise.")

    with st.sidebar:
        st.header("What you can ask")
        st.markdown(
            "- `Tell me about TSLA`\n"
            "- `Show MSFT data`\n"
            "- `What is RSI?`\n"
            "- `What is a moving average?`"
        )
        st.write("Supported stocks: " + ", ".join(SUPPORTED_TICKERS))
        st.caption(f"Questions use {OLLAMA_MODEL} at {OLLAMA_HOST}. If it is not running: "
                   "docker start ollama")
        st.caption("For forecasts and charts use the advanced chatbot "
                   "(chatbot/ai_prediction_chatbot.py).")
        st.caption(f"Run this page with: streamlit run chatbot/investment_chatbot.py "
                   f"--server.port {PORT}")
        st.button("Clear chat", on_click=clear_chat)

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(_escape_dollars(msg["text"]))

    prompt = st.chat_input("Ask about AAPL, MSFT, GOOGL, AMZN or TSLA...")
    if prompt:
        st.session_state.messages.append({"role": "user", "text": prompt})
        with st.chat_message("user"):
            st.markdown(_escape_dollars(prompt))

        with st.spinner(f"Working on it. The first Llama answer can take about 40 seconds..."):
            result = bot.get_response(prompt)

        st.session_state.messages.append({"role": "assistant", "text": result["text"]})
        with st.chat_message("assistant"):
            st.markdown(_escape_dollars(result["text"]))


if __name__ == "__main__":
    main()