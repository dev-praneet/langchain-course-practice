from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
# from langchain_core.prompts import PromptTemplate
from langchain.agents import create_agent
from langchain_tavily import TavilySearch
from schema import AgentResponse

load_dotenv()
# I want to add a search agent with structured output
def main():
    llm = ChatOpenAI(model_name="gpt-6-luna", temperature=1)

    tools = [TavilySearch()]
    agent = create_agent(
        model=llm,
        tools=tools,
        response_format=AgentResponse
    )


    # chain = summary_prompt_template | llm
    response = agent.invoke({
        "messages": [
            {
                "role": "user",
                "content": "search for three job postings for AI engineer using Langchain in Bengaluru, India"
            }
        ]
    })

    structured = response.get("structured_response", None)
    print(structured if structured is not None else response)
    

if __name__ == "__main__":
    main()
