import asyncio
import os
import time
from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.genai.errors import APIError

load_dotenv()

API = os.getenv("GEMINI_API_KEY")
MODEL = "gemini-3.5-flash-lite"

SYSTEM_PROMPT = (
    "Act as a Professional AI engineer and explain the AI engineering concept "
    "in short max 2 lines form with easy and simple language."
)

NUM_CHATS = 10
MAX_RETRIES = 3

INPUT_PRICE_PER_M = 0.75
OUTPUT_PRICE_PER_M = 3.75

CHAT_MESSAGES = [
    "What is RAG?",
    "How do embeddings work in it?",
    "What is a vector database?",
    "What is chunking and why does it matter?",
    "How do you evaluate a RAG pipeline?",
]


async def send_with_retry(
    client: genai.Client,
    chat_id: int,
    turn: int,
    contents: list[types.Content],
):
    """Send a single chat turn with exponential backoff on 429 rate-limit errors."""
    for attempt in range(MAX_RETRIES + 1):
        t_start = time.perf_counter()
        try:
            response = await client.aio.models.generate_content(
                model=MODEL,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    temperature=0,
                ),
            )
            elapsed = time.perf_counter() - t_start
            return response, elapsed
        except APIError as e:
            if e.code == 429 and attempt < MAX_RETRIES:
                wait_time = 2**attempt
                print(
                    f"[Chat {chat_id:02d} | Turn {turn}] 429 rate limit. "
                    f"Retrying in {wait_time}s..."
                )
                await asyncio.sleep(wait_time)
                continue
            print(f"[Chat {chat_id:02d} | Turn {turn}] API Error {e.code}: {e.message}")
            return None, time.perf_counter() - t_start
        except Exception as e:
            print(f"[Chat {chat_id:02d} | Turn {turn}] Error: {e}")
            return None, time.perf_counter() - t_start


async def run_chat(client: genai.Client, chat_id: int, messages: list[str]) -> dict:
    """Run one multi-turn chat session sequentially."""
    history: list[types.Content] = []
    stats = {
        "chat_id": chat_id,
        "succeeded": 0,
        "failed": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "thinking_tokens": 0,
        "latencies": [],
    }

    for turn, text in enumerate(messages, start=1):
        user_msg = types.Content(role="user", parts=[types.Part(text=text)])
        response, elapsed = await send_with_retry(
            client, chat_id, turn, history + [user_msg]
        )
        stats["latencies"].append(elapsed)

        if not response or not response.text:
            stats["failed"] += 1
            print(f"[Chat {chat_id:02d} | Turn {turn}] Failed ({elapsed:.2f}s)")
            continue

        reply_text = response.text.strip()
        history.append(user_msg)
        history.append(types.Content(role="model", parts=[types.Part(text=reply_text)]))
        stats["succeeded"] += 1

        if response.usage_metadata:
            stats["input_tokens"] += response.usage_metadata.prompt_token_count or 0
            stats["output_tokens"] += response.usage_metadata.candidates_token_count or 0
            stats["thinking_tokens"] += response.usage_metadata.thoughts_token_count or 0

        print(f"[Chat {chat_id:02d} | Turn {turn}] OK ({elapsed:.2f}s): {reply_text}")

    return stats


async def main():
    if not API:
        raise SystemExit("GEMINI_API_KEY missing in .env")

    client = genai.Client(api_key=API)
    print(f"Starting {NUM_CHATS} concurrent chats ({len(CHAT_MESSAGES)} messages each)...\n")

    t_start = time.perf_counter()
    results = await asyncio.gather(
        *(run_chat(client, chat_id, CHAT_MESSAGES) for chat_id in range(1, NUM_CHATS + 1))
    )
    total_wall_time = time.perf_counter() - t_start

    total_ok = sum(r["succeeded"] for r in results)
    total_fail = sum(r["failed"] for r in results)
    total_in = sum(r["input_tokens"] for r in results)
    total_out = sum(r["output_tokens"] for r in results)
    total_think = sum(r["thinking_tokens"] for r in results)
    all_latencies = [lat for r in results for lat in r["latencies"]]
    avg_latency = sum(all_latencies) / len(all_latencies) if all_latencies else 0.0

    total_cost = (
        (total_in / 1_000_000) * INPUT_PRICE_PER_M
        + ((total_out + total_think) / 1_000_000) * OUTPUT_PRICE_PER_M
    )

    print("\n--- Summary ---")
    print(f"Total wall time : {total_wall_time:.2f}s")
    print(f"Messages OK/Fail: {total_ok}/{total_fail} (of {NUM_CHATS * len(CHAT_MESSAGES)})")
    print(f"Avg latency/turn: {avg_latency:.2f}s")
    print(f"Tokens (in/out/think): {total_in} / {total_out} / {total_think}")
    print(f"Estimated cost  : ${total_cost:.6f}")


if __name__ == "__main__":
    asyncio.run(main())
