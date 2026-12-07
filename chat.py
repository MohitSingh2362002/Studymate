from tenacity import asyncio
from google.genai.errors import APIError
from google.genai import types
from dotenv import load_dotenv
import os 
from google import genai
from pydantic import BaseModel, ValidationError
import time
load_dotenv()

API = os.getenv("GEMINI_API_KEY")

CLIENT=genai.Client(api_key=API)

MODEL = "gemini-3.5-flash-lite"

SYSTEM_PROMPT = """
Act as a Professional Assistant and answer the user Question from the received context in short max 3 lines form with easy and simple language if question not related to the context then say i don't know.
"""

CONVERSATION_HISTORY = [
]
INPUT_P = 0.30
OUTPUT_P = 2.50




class JsonOutput(BaseModel):
    answer: str
    confidence: float
    follow_up: str


class output(BaseModel):
    text: str 
    total_time : float
    TTFT : float
    input_token : int
    output_token : int
    thinking_token : int
    cost : float

    
def askgemini(user_msg: types.Content |None = None , CONVERSATION_HISTORY:list = [] , prompt = None):
    """ 
    send a prompt to the gemini model and get the response 
    """
    MAX_ATTEMPT = 0 
    # print("Prompt : ",prompt)
    while MAX_ATTEMPT < 4:
        t_start = time.perf_counter()
        t_first = None
        full_response = []
        try:
            response = CLIENT.models.generate_content_stream(
                    model="gemini-3.5-flash-lite", 
                    contents=prompt if prompt else CONVERSATION_HISTORY + [user_msg],
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_PROMPT,
                        temperature=0,
                    )
                    )
            usage = None
            print("Gemini: ", end="", flush=True)
            count =0
            for chunk in response:
                count +=1
                if chunk.text:
                    if t_first is None:
                        t_first = time.perf_counter()
                    print(chunk.text, end="", flush=True)
                    full_response.append(chunk.text)
                if chunk.usage_metadata:
                    usage = chunk.usage_metadata   
            if not full_response:
                print("No reply received.")
                return None
            t_end = time.perf_counter()
            ttft = t_first - t_start
            timetotal = t_end - t_start
            
            
            return "".join(full_response) , timetotal , usage , ttft

        except APIError as e:
            if e.code == 429 and not full_response:
                if MAX_ATTEMPT<3:
                    wait_time = 2** MAX_ATTEMPT
                    print(f"\nRate limited (429). Retrying in {wait_time}s...")
                    time.sleep(wait_time)
                    MAX_ATTEMPT += 1
                    continue
                print("\nRate limit reached. Stopped after 3 retries. Please try again later.")
                return None
            print("API Error ",e.code ,e.message)
            return None

        except Exception as e:
            print(f"\nError: {e}")            
            return None

def askjson(user_msg:types.Content , CONVERSATION_HISTORY:list):
    """
    It gave answer in the json prompt by validating from pydantic
    """
    MAX_ATTEMPT = 0
    json_retry = 0
    while MAX_ATTEMPT < 4:
        t_start = time.perf_counter()
        ttft = None
        try:
            response = CLIENT.models.generate_content(
                model="gemini-3.5-flash-lite", 
                contents=CONVERSATION_HISTORY + [user_msg],
                config= types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    temperature=0,
                    response_mime_type="application/json",
                    response_schema= JsonOutput
                    )
                )
            t_end = time.perf_counter()

            timetotal = t_end - t_start
            usage = response.usage_metadata 

            reply = JsonOutput.model_validate_json(response.text)
            return reply.model_dump_json(indent=2) , timetotal ,usage, ttft
        
        except ValidationError as e:
            if json_retry < 1:
                json_retry += 1
                continue
            print("validation failed ",e)
            return None
        
        except APIError as e:
            if e.code == 429:
                if MAX_ATTEMPT < 3:
                    wait_time = 2** MAX_ATTEMPT
                    print(f"\nRate limited (429). Retrying in {wait_time}s...")
                    time.sleep(wait_time)
                    MAX_ATTEMPT += 1
                    continue
                print("\nRate limit reached. Stopped after 3 retries. Please try again later.")
                return None
            print("API Error ",e.code ,e.message)
            return None

        except Exception as e:
            print(f"Error : {e}")
            return None


def main():
    if not API:
        raise SystemExit("GEMINI_API_KEY missing in .env")

    while True:
        user_input = input("You: ").strip()
        if not user_input:
            continue
        if user_input.lower() in ["exit", "quit", "close"]:
            print("Thanks for Chat with us")
            break
        if user_input.startswith("/json"):
            clean_input = user_input[5:].strip()
            if not clean_input:
                continue
            user_msg = types.Content(role="user", parts=[types.Part(text=clean_input)])
            response = askjson(user_msg, CONVERSATION_HISTORY)
        else:
            user_msg = types.Content(role="user", parts=[types.Part(text=user_input)])
            response = askgemini(user_msg, CONVERSATION_HISTORY)
        if response:
            CONVERSATION_HISTORY.append(user_msg)
            CONVERSATION_HISTORY.append(types.Content(role="model", parts=[types.Part(text=response[0])]))
            if response[2] is None:
                continue
            input_token =  response[2].prompt_token_count or 0
            output_token = response[2].candidates_token_count or 0
            thinking_token = response[2].thoughts_token_count or 0
            input_pricing = (input_token/1_000_000) * INPUT_P
            output_pricing = (output_token/1_000_000) * OUTPUT_P
            thinking_pricing = (thinking_token/1_000_000) * OUTPUT_P
            total_cost = input_pricing + output_pricing + thinking_pricing

            if user_input.startswith("/json"):
                print("\nResponse:", response[0])
            ttft_text = f"{response[3]:.2f}s" if response[3] is not None else "n/a"
            print(f"\n[in {input_token} | out {output_token} | think {thinking_token} "
                f"| total {response[1]:.2f}s | ttft {ttft_text} | ${total_cost:.6f}]\n")




        


if __name__ == "__main__":
    main()
    





