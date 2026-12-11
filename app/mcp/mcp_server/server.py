from pydantic import Field
from typing import Annotated
from app.agent.searchAgent import search_notes, get_weak_topics
from mcp.server import MCPServer

mcp = MCPServer("StudyMate")

@mcp.tool()
def search(query: Annotated[str, Field(min_length=3, max_length=300)]) -> list[dict]:
    """Search the user's study notes. Use this for any question about AI engineering concepts before answering."""
    notes = search_notes(query)
    print(f"Found {len(notes)} notes.")
    return [
        {
            "file_name": note["file_name"],
            "page": note["page"],
            "content": note["Content"],
        }
        for note in notes
    ]


@mcp.tool()
def weak_topics() -> list[dict]:
    """Get the weak topics of the user based on their previous quiz scores."""
    topic = get_weak_topics()
    print(f"Found {len(topic)} weak topics.")
    return topic



if __name__ == "__main__":
    mcp.run()

