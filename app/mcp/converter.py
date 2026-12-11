

from google.genai import types

def mcp_tool_to_gemini(tool):
    schema = tool.input_schema or {}

    if not schema.get("properties"):
        return types.FunctionDeclaration(
        name= tool.name,
        description= tool.description,
    )
    
    
    return types.FunctionDeclaration(
        name= tool.name,
        description= tool.description,
        parameters_json_schema= schema
    )