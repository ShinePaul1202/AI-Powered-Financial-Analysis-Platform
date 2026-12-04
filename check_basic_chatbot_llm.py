"""Real Llama test of the basic chatbot (Ollama must be running). No Spark.
Changes no project files."""
import time

from chatbot.investment_chatbot import InvestmentChatbot

bot = InvestmentChatbot()
row = bot.db.get_stock_data("MSFT", 1).iloc[-1]
print("Database says (MSFT): date", row["date"], "| close", round(float(row["close"]), 2),
      "| RSI", round(float(row["rsi"]), 1))

questions = [
    "What is a moving average?",                              # general question
    "What is the current RSI of MSFT and what does it mean?", # database context
    "Will Tesla go up?",                                      # forecast-like, not caught by the guard
]
for q in questions:
    started = time.time()
    r = bot.get_response(q)
    print(f"\n===== {q}  ({time.time() - started:.1f} s, intent = {r['intent']}) =====")
    print(r["text"])