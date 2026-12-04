from dotenv import load_dotenv
import os
from google import genai

load_dotenv()

API= os.getenv("GEMINI_API_KEY")

def askgemini(prompt :str) -> str:
    client =genai.Client(api_key=API)
    response = client.models.generate_content(model="gemini-3.5-flash-lite", contents=prompt)
    return response.text or ""


if __name__ == "__main__" :
    while True:
        query= "what are the Context window"
        response = askgemini(query)
        print(response)
        break