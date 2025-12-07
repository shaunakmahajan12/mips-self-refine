import os
from google import generativeai as genai

os.environ["GEMINI_API_KEY"] = "AIzaSyB7_MOVnzbzQyWeJ97_Y-LpfZU9lgHFuiA"

genai.configure(api_key=os.environ["GEMINI_API_KEY"])
model = genai.GenerativeModel("gemini-2.0-flash")
print(model.generate_content("Hello").text)
