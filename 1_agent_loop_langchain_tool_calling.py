from dotenv import load_dotenv

from langchain.tools import tool
from langchain.chat_models import init_chat_model
from langchain_core.messages import SystemMessage, ToolMessage, HumanMessage
from langsmith import traceable

MAX_ITERATIONS = 10
MODEL_NAME = "gpt-6-luna"

load_dotenv()

@tool
def get_product_price(product_name: str) -> float:
    """
    returns the price of the product from the catalogue
    defined within this function's body
    based on the product's name
    """
    price = {
        "laptop": 1229,
        "keyboard": 374,
        "mouse": 249
    }
    return price.get(product_name, 0.0)

@tool
def apply_discount(price: float, discount_tier: str) -> float:
    """
    applies discount on the specified price based on the discount tier
    and returns the price post discount
    available discount tiers are: "bronze", "silver", "gold"
    """
    discount_percentage = {
        "bronze": 5,
        "silver": 10,
        "gold": 15
    }

    return price * (1 - discount_percentage.get(discount_tier, 0) / 100)


# Agent loop

@traceable(name="Langchain agent loop")
def run_agent(question: str):
    tools = [get_product_price, apply_discount]
    tools_dict = { tool.name: tool for tool in tools }

    llm = init_chat_model(MODEL_NAME, temperature=1)
    llm_with_tools = llm.bind_tools(tools)

    print(f"Question: {question}")
    print("=" * 50)

    messages = [
        SystemMessage(
            content=(
            "You are a helpful shopping assistant"
            "You help user calculate the price of a product after applying discount"
            "You have access to get_product_price and apply_discount tools.\n\n"
            "Strict rules which you must follow exactly:\n"
            "1. You must use the product catalogue and not guess the price of the product.\n"
            "2. Only call the apply_discout tool after you get the price using the get_product_price tool."
            " Use the price from the get_product_price tool and don't pass a guessed price.\n"
            "3. Never calculate the discounted price yourself, always you the apply_discount tool.\n"
            )
        ),
        HumanMessage(
            content=question
        )
    ]

    for iteration in range(1, MAX_ITERATIONS + 1):
        print(f"Iteration: {iteration}")

        ai_message = llm_with_tools.invoke(messages)
        tool_calls = ai_message.tool_calls

        if not tool_calls:
            print(f"Final Answer: {ai_message.content}")
            return ai_message.content

        # for a lean implementation, only consider the first tool call
        tool_call = tool_calls[0]
        tool_name = tool_call.get("name")
        tool_args = tool_call.get("args", {})
        tool_call_id = tool_call.get("id")

        print(f" [Tool selected: {tool_name}] with args: {tool_args}")

        tool_to_use = tools_dict.get(tool_name)
        if not tool_to_use:
            raise ValueError(f"Tool {tool_name} not found in tools dictionary")

        observation = tool_to_use.invoke(tool_args)
        print(f" [Tool observation: {observation}]")

        messages.append(ai_message)
        messages.append(
            ToolMessage(
                content=observation,
                tool_call_id=tool_call_id
            )
        )

    print("Max iterations reached without a final answer.")
    return None

if __name__ == "__main__":
    question = "What is the price of a laptop after applying gold discount?"
    run_agent(question)
