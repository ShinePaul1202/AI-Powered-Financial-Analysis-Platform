"""Checks that (1) database context reaches Llama and (2) the Ollama-down message works.
No Spark. Changes no project files."""
import time

from chatbot.ai_prediction_chatbot import AIPredictionChatbot

bot = AIPredictionChatbot()
row = bot.query_database("AAPL", 1).iloc[-1]
print("Database says: date", row["date"], "| close", round(float(row["close"]), 2),
      "| RSI", round(float(row["rsi"]), 1), "| MA_7", round(float(row["ma_7"]), 2))

question = "What is the current RSI of AAPL and what does it mean?"
started = time.time()
r = bot.get_response(question)
print(f"\n===== {question}  ({time.time() - started:.1f} s, intent = {r['intent']}) =====")
print(r["text"])