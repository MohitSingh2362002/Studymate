from chat import CLIENT
from app.mcp.converter import mcp_tool_to_gemini
import asyncio
from google.genai import types

from mcp import Client


async def main() -> None:
    async with Client("http://localhost:8000/mcp") as client:
        result = await client.list_tools()
        declaration = [mcp_tool_to_gemini(tool) for tool in result.tools]
        print(declaration) 

        for question in ["What is tokenization?", "What are my weak topics?"]:
            response = CLIENT.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=question,
                config=types.GenerateContentConfig(
                    tools=[types.Tool(function_declarations=declaration)],
                    automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
                ),
            )
            print(question, "->", response.function_calls)


        


    


asyncio.run(main())