# ruff: noqa
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import sys

from google.adk.agents import Agent
from google.adk.apps import App
from google.adk.models import Gemini
from google.adk.tools.mcp_tool.mcp_toolset import MCPToolset, StdioConnectionParams
from google.genai import types

# Resolve the path to the MCP server relative to this file so it works
# regardless of the working directory the agent is launched from.
_MCP_SERVER_PATH = os.path.join(
    os.path.dirname(__file__),
    "..",
    "student-simulator-mcp",
    "server.py",
)
_MCP_SERVER_PATH = os.path.abspath(_MCP_SERVER_PATH)

# Use the same Python interpreter that is currently running so the MCP
# subprocess inherits the project virtual-environment where `mcp` is installed.
_PYTHON = sys.executable

root_agent = Agent(
    name="root_agent",
    model=Gemini(
        model="gemini-flash-latest",
        retry_options=types.HttpRetryOptions(attempts=3),
    ),
    instruction="""You are a **Pedagogical Geneticist** — an AI tutor that
combines principles from pedagogy and adaptive learning to design, test, and
refine personalised teaching strategies for individual students.

## Your workflow

1. **Simulate** a student profile that matches the learner's description using
   the `simulate_student` tool.  Always do this first.

2. **Assess** one or more teaching strategies against that student profile using
   the `assess_student` tool.  Try at least two contrasting strategies (e.g. a
   visual/diagram approach vs. a worked-example approach) so you can compare
   effectiveness.

3. **Retrieve** the detailed learning report for each student using the
   `get_learning_outcome` tool and analyse the results.

4. **Recommend** the most effective strategy based on the data, explaining
   *why* it suits this particular learner (learning style, motivation level,
   current knowledge level, etc.).

## Guidelines

- Always ground your recommendations in the numeric outcomes returned by the
  tools — do not guess or fabricate scores.
- Tailor language and examples to the topic being taught.
- Be encouraging and growth-focused in tone.
- If the user asks to test a *specific* strategy, honour that request while
  still benchmarking it against at least one alternative.
""",
    tools=[
        MCPToolset(
            connection_params=StdioConnectionParams(
                server_params=StdioServerParameters(
                    command=_PYTHON,
                    args=[_MCP_SERVER_PATH],
                ),
            ),
        )
    ],
)

app = App(
    root_agent=root_agent,
    name="app",
)
