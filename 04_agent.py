import asyncio
from pathlib import Path

from dotenv import load_dotenv

from langchain.mcp import MCPAdapter
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent

SERVER_FILE = Path(__file__).with_name(name="docs.py")


async def ask_docs(server_address):
    load_dotenv()
    async with MCPAdapter(target=server_address) as adapter:
        print("MCP client: ", type(adapter.client).__name__)
        tools = await adapter.list_tools()

        if not tools:
            raise RuntimeError("Check the available tools!")

        for tool in tools:
            print("Available: ", tool.name, "-", tool.description)
            print("LangChain tools: ", type(tool).__name__, "Inputs: ", tool.args)

        llm = ChatOpenAI(model="gpt-6-luna")

        agent = create_agent(
            model=llm,
            tools=tools,
            system_prompt="Check the official documentation before answering"
        )

        result = await agent.ainvoke(input={
            "messages": [
                {
                    "role": "user",
                    "content": "Which import lets create_agent use MCP tools with "
                    "Langchain's built-in Python integration? Link the guide."
                }
            ]
        })

        for message in result["messages"]:
            if message.type == "ai":
                for call in message.tool_calls:
                    print("Requested:", call["name"], call["args"])
            elif message.type == "tool":
                print("Returned: ", message.name, message.status)

        print(result["messages"][-1].text)

if __name__ == "__main__":
    asyncio.run(main=ask_docs(server_address=SERVER_FILE))
