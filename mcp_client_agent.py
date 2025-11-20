import os
import asyncio
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain.agents import create_agent


async def main():
    # Check if API key is set
    if "GEMINI_API_KEY" not in os.environ:
        raise ValueError("Set the GEMINI_API_KEY environment variable.")

    # Initialize Google Gemini LLM
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.2)

    # Start MCP client to run your MCP server as subprocess
    client = MultiServerMCPClient({
        "math": {
            "transport": "stdio",
            "command": "python",
            "args": ["math_server.py"],  # Path to your MCP server file
        }
    })

    # Get exposed tools dynamically
    tools = await client.get_tools()
    print(f"Loaded tools: {[t.name for t in tools]}")

    # Define prompt template for system and user message roles
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful assistant capable of using math tools."),
        ("user", "{input}"),
    ])

    # Create an agent that manages LLM + tools + prompt
    agent = create_agent(model=llm, tools=tools, system_prompt=prompt)

    # Example user query
    query = "What is (5 plus 7) multiplied by 3?"

    # Use the agent asynchronously
    result = await agent.ainvoke(query)
    print("Agent response:", result)

    # Clean up MCP client
    await client.aclose()


if __name__ == "__main__":
    asyncio.run(main())
