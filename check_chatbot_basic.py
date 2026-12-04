"""Read-only check of the chatbot: intent detection and database answers.
No Spark and no Ollama are started."""
from chatbot.ai_prediction_chatbot import AIPredictionChatbot

bot = AIPredictionChatbot()

# (message, expected intent, expected ticker, expected days)
cases = [
    ("Predict AAPL next 7 days", "prediction", "AAPL", 7),
    ("Show TSLA data", "data", "TSLA", 7),
    ("Tell me about MSFT", "data", "MSFT", 7),
    ("How is Amazon doing?", "data", "AMZN", 7),
    ("Will Tesla go up?", "prediction", "TSLA", 7),
    ("Forecast Google for 30 days", "prediction", "GOOGL", 14),
    ("Predict next 5 days", "prediction", None, 5),
    ("What is RSI?", "chat", None, 7),
    ("What is data science?", "chat", None, 7),
    ("Is AAPL a good buy?", "chat", "AAPL", 7),
    ("Show AAPL and MSFT data", "data", "AAPL", 7),
]

print("=== detect_intent ===")
failed = 0
for message, intent, ticker, days in cases:
    got = bot.detect_intent(message)
    ok = (got["intent"], got["ticker"], got["days"]) == (intent, ticker, days)
    failed += not ok
    print(("PASS" if ok else "FAIL"), "|", message, "->",
          got["intent"], got["ticker"], got["days"],
          "" if ok else f"(expected {intent}, {ticker}, {days})")
print(f"{len(cases) - failed} of {len(cases)} passed")

print("\n=== quirk to observe (no expected result) ===")
print(bot.detect_intent("Show AAPL data for the next 10 days"))

print("\n=== data answer: Show TSLA data ===")
r = bot.get_response("Show TSLA data")
print("intent:", r["intent"])
print(r["text"])
print("table shape:", None if r["table"] is None else r["table"].shape)
print(r["table"].head(3).to_string() if r["table"] is not None else "no table")

print("\n=== no ticker given: Predict next 5 days ===")
r = bot.get_response("Predict next 5 days")
print(r["intent"], "|", r["text"])

print("\n=== empty message ===")
r = bot.get_response("   ")
print(r["intent"], "|", r["text"])