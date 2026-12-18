"""
Basic Investment Chatbot using Ollama (Llama 3.2).

Provides a clean LLM conversational wrapper for general financial literacy
questions, with an informative built-in fallback if Ollama is offline.
"""

import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.config import OLLAMA_MODEL

try:
    import ollama
except ImportError:
    ollama = None


FINANCIAL_FALLBACK_KB = {
    "rsi": (
        "**RSI (Relative Strength Index)** is a momentum oscillator ranging from 0 to 100 "
        "computed over 14 trading days: `RSI = 100 - 100 / (1 + Avg Gain / Avg Loss)`. "
        "Values above 70 typically signal overbought conditions, while values below 30 "
        "signal oversold conditions."
    ),
    "moving average": (
        "**Moving Average (MA)** smooths price action over a rolling window (e.g., 7, 30, or 90 days). "
        "When a short-term MA crosses above a long-term MA (golden cross), it indicates bullish momentum; "
        "when it crosses below (death cross), it signals bearish momentum."
    ),
    "sharpe": (
        "**Sharpe Ratio** measures risk-adjusted return: `Mean(Daily Return) / StdDev(Daily Return)`. "
        "A higher Sharpe ratio means stronger returns per unit of volatility."
    ),
    "volatility": (
        "**Volatility** measures the dispersion of a stock's price over time (here computed as the "
        "30-day rolling standard deviation of closing prices). Higher volatility implies higher price risk."
    ),
    "gbt": (
        "**Gradient Boosted Trees (GBT)** is an ensemble machine learning algorithm that builds "
        "decision trees sequentially, with each tree correcting residual errors of the prior ensemble."
    ),
}


class InvestmentChatbot:
    """Basic conversational financial assistant powered by Ollama Llama 3.2."""

    SYSTEM_PROMPT = (
        "You are a helpful, concise AI financial education assistant. "
        "Explain financial indicators, stock market concepts, and machine learning "
        "methods clearly. Always note that insights are for educational purposes only "
        "and not financial advice."
    )

    def __init__(self, model=OLLAMA_MODEL):
        self.model = model
        self.history = [{"role": "system", "content": self.SYSTEM_PROMPT}]

    def _fallback_answer(self, question):
        q = question.lower()
        for keyword, answer in FINANCIAL_FALLBACK_KB.items():
            if keyword in q:
                return f"{answer}\n\n*(Offline fallback mode: start Ollama with `docker start ollama` for full Llama 3.2 responses.)*"
        return (
            "Ollama is currently not reachable at localhost:11434. "
            "Start the Ollama Docker container (`docker start ollama`) and pull `llama3.2` "
            "to enable live LLM answers, or ask about RSI, moving averages, volatility, "
            "Sharpe ratio, or stock predictions."
        )

    def chat(self, user_message):
        """Send a message to Llama 3.2 via Ollama and return the assistant reply."""
        self.history.append({"role": "user", "content": user_message})
        if ollama is not None:
            try:
                response = ollama.chat(model=self.model, messages=self.history)
                reply = response["message"]["content"]
                self.history.append({"role": "assistant", "content": reply})
                return reply
            except Exception:
                pass

        reply = self._fallback_answer(user_message)
        self.history.append({"role": "assistant", "content": reply})
        return reply


def run_cli():
    """Run an interactive terminal session for the basic chatbot."""
    bot = InvestmentChatbot()
    print("=" * 60)
    print(f"Basic Investment Chatbot (Model: {bot.model})")
    print("Type 'exit' or 'quit' to end the session.")
    print("=" * 60)

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break
        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit", "/bye"}:
            print("Goodbye!")
            break
        print(f"\nBot: {bot.chat(user_input)}")


if __name__ == "__main__":
    run_cli()
