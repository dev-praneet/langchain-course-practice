import asyncio
from dotenv import load_dotenv
from pathlib import Path

from fastmcp import Client
from fastmcp.client.group import ClientGroup

from langchain.mcp import MCPAdapter
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent


DOCS_FILE_SERVER = Path(__file__).with_name("docs.py")
LINKS_FILE_SERVER = Path(__file__).with_name("links.py")


async def main():
    load_dotenv()

    group = ClientGroup(
        clients={
            "guide": Client(transport=DOCS_FILE_SERVER),
            "links": Client(transport=LINKS_FILE_SERVER)
        }
    )

    async with MCPAdapter(target=group) as adapter:
        tools = await adapter.list_tools()
        print("Available tools: ", [tool.name for tool in tools])

        llm = ChatOpenAI(model="gpt-6-luna")
        agent = create_agent(
            model=llm,
            tools=tools
        )

        result = await agent.ainvoke(input={
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Use guide_search_docs to find the Python MCP overview "
                        "with the query 'python/langchain/mcp/index'. "
                        "Pass the URL it returns to links_host. "
                        "Give me the URL and the hostname."
                    )
                }
            ]
        })

        print(result["messages"][-1].text)


if __name__ == "__main__":
    asyncio.run(main=main())
