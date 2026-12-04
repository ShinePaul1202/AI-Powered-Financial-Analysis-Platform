"""Forecast test of the chatbot (starts Spark with the chatbot's 1g setting).
Run it with the Ollama container stopped. Changes no project files."""
import base64
import time

from chatbot.ai_prediction_chatbot import AIPredictionChatbot

bot = AIPredictionChatbot()
try:
    for run in (1, 2):
        started = time.time()
        r = bot.get_response("Predict AAPL next 7 days")
        print(f"\n===== RUN {run}: {time.time() - started:.1f} s, intent = {r['intent']} =====")
        print(r["text"])
        if r["table"] is not None:
            print(r["table"].to_string(index=False))
        if r["image"]:
            print("image: base64 PNG,", len(r["image"]), "characters")
            if run == 1:
                with open("chatbot_test_forecast.png", "wb") as f:
                    f.write(base64.b64decode(r["image"]))
                print("chart saved as chatbot_test_forecast.png")
        if run == 1:
            first_table = r["table"]
        else:
            print("\nSame table in run 1 and run 2:", first_table.equals(r["table"]))
finally:
    bot.close()