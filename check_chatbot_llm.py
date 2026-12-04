"""Llama 3.2 test of the chatbot (no Spark, no forecast). Changes no project files."""
import time

from chatbot.ai_prediction_chatbot import AIPredictionChatbot

bot = AIPredictionChatbot()
questions = [
    "What is RSI?",                 # general question, no ticker
    "Is AAPL a good buy?",          # ticker context from the database + advice request
]
for q in questions:
    started = time.time()
    r = bot.get_response(q)
    print(f"\n===== {q}  ({time.time() - started:.1f} s, intent = {r['intent']}) =====")
    print(r["text"])
    