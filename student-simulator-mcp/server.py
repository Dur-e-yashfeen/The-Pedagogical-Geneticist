# server.py
import json
import random
# pyrefly: ignore [missing-import]
from mcp.server import Server, NotificationOptions
from mcp.server.models import InitializationOptions
import mcp.types as types

# --- In-memory storage for student data ---
student_db = {}
outcome_db = {}

# --- Tool implementations ---

async def simulate_student(learning_style: str, topic: str) -> str:
    """Create a simulated student profile."""
    student_id = f"student_{random.randint(1000, 9999)}"
    profile = {
        "id": student_id,
        "learning_style": learning_style,
        "topic": topic,
        "knowledge_level": round(random.uniform(0.1, 0.9), 2),
        "learning_rate": round(random.uniform(0.2, 0.6), 2),
        "motivation": round(random.uniform(0.3, 0.9), 2)
    }
    student_db[student_id] = profile
    return json.dumps(profile, indent=2)

async def assess_student(student_id: str, teaching_strategy: str) -> str:
    """Evaluate a teaching strategy against a student."""
    if student_id not in student_db:
        return f"Error: Student {student_id} not found."

    student = student_db[student_id]
    # Simulate a learning outcome based on strategy and student attributes
    base = student["knowledge_level"]
    boost = random.uniform(0.05, 0.25)  # strategy effectiveness
    outcome = min(base + boost, 1.0)

    outcome_db[student_id] = {
        "student": student,
        "strategy": teaching_strategy,
        "outcome": round(outcome, 2),
        "improvement": round(outcome - base, 2)
    }
    return json.dumps(outcome_db[student_id], indent=2)

async def get_learning_outcome(student_id: str) -> str:
    """Retrieve the detailed learning report for a student."""
    if student_id not in outcome_db:
        return f"Error: No outcome recorded for student {student_id}."
    return json.dumps(outcome_db[student_id], indent=2)

# --- MCP Server Setup ---

# Create the server instance
server = Server("student-simulator")

# Register the tools
@server.list_tools()
async def handle_list_tools() -> list[types.Tool]:
    return [
        types.Tool(
            name="simulate_student",
            description="Create a simulated student profile with a given learning style and topic.",
            inputSchema={
                "type": "object",
                "properties": {
                    "learning_style": {"type": "string", "enum": ["visual", "auditory", "kinesthetic", "reading/writing", "mixed"]},
                    "topic": {"type": "string"}
                },
                "required": ["learning_style", "topic"]
            }
        ),
        types.Tool(
            name="assess_student",
            description="Evaluate a teaching strategy against a student and record the outcome.",
            inputSchema={
                "type": "object",
                "properties": {
                    "student_id": {"type": "string"},
                    "teaching_strategy": {"type": "string"}
                },
                "required": ["student_id", "teaching_strategy"]
            }
        ),
        types.Tool(
            name="get_learning_outcome",
            description="Retrieve the detailed learning report for a student.",
            inputSchema={
                "type": "object",
                "properties": {
                    "student_id": {"type": "string"}
                },
                "required": ["student_id"]
            }
        )
    ]

@server.call_tool()
async def handle_call_tool(
    name: str, arguments: dict | None
) -> list[types.TextContent | types.ImageContent | types.EmbeddedResource]:
    if name == "simulate_student":
        learning_style = arguments.get("learning_style", "mixed")
        topic = arguments.get("topic", "general")
        result = await simulate_student(learning_style, topic)
        return [types.TextContent(type="text", text=result)]

    elif name == "assess_student":
        student_id = arguments.get("student_id")
        teaching_strategy = arguments.get("teaching_strategy", "default")
        result = await assess_student(student_id, teaching_strategy)
        return [types.TextContent(type="text", text=result)]

    elif name == "get_learning_outcome":
        student_id = arguments.get("student_id")
        result = await get_learning_outcome(student_id)
        return [types.TextContent(type="text", text=result)]

    else:
        raise ValueError(f"Unknown tool: {name}")

# --- Run the server ---
async def main():
    from mcp.server.stdio import stdio_server

    async with stdio_server() as (read_stream, write_stream):
        await server.run(
            read_stream,
            write_stream,
            server.create_initialization_options()
        )

if __name__ == "__main__":
    import asyncio
    asyncio.run(main())
