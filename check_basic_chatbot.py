"""Check of the basic chatbot WITHOUT Ollama. No Spark. Changes no project files.
Run it with the ollama container stopped."""
from chatbot.investment_chatbot import InvestmentChatbot

bot = InvestmentChatbot()

# (message, expected intent, texts that must appear in the answer)
cases = [
    ("Tell me about TSLA", "data", ["TSLA", "$380.14", "61.5", "$376.33", "$381.28", "$361.41"]),
    ("Show AAPL data", "data", ["AAPL", "$355.58", "61.6", "$350.69"]),
    ("How is Amazon doing?", "data", ["AMZN"]),
    ("Predict AAPL next 7 days", "info", ["does not make forecasts"]),
    ("Forecast Tesla for 5 days", "info", ["does not make forecasts"]),
    ("   ", "empty", ["Please type a question"]),
    ("What is RSI?", "chat", ["cannot be reached", "docker start ollama"]),
    ("Is AAPL a good buy?", "chat", ["cannot be reached", "docker start ollama"]),
]

failed = 0
for message, intent, needles in cases:
    r = bot.get_response(message)
    missing = [n for n in needles if n not in r["text"]]
    ok = r["intent"] == intent and not missing
    failed += not ok
    print(("PASS" if ok else "FAIL"), "|", repr(message), "->", r["intent"],
          "" if ok else f"(expected {intent}; missing {missing})")
print(f"{len(cases) - failed} of {len(cases)} passed")

print("\n=== full answer: Tell me about TSLA ===")
print(bot.get_response("Tell me about TSLA")["text"])

print("\n=== full answer: What is RSI? (Ollama stopped) ===")
print(bot.get_response("What is RSI?")["text"])

print("\n=== observation, no expected result: Will Tesla go up? ===")
r = bot.get_response("Will Tesla go up?")
print(r["intent"], "|", r["text"][:150])