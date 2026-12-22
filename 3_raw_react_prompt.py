import inspect
import re
from urllib import response

from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langsmith import traceable

MAX_ITERATIONS = 10
MODEL_NAME = "gpt-4.1-mini" # this model supports stop argument probably
# MODEL_NAME = "gpt-6-luna"

load_dotenv()

@traceable(run_type="tool")
def get_product_price(product_name: str) -> float:
    """
    Gives the price of the product from the catalogue defined
    in this function's body based on the product's name
    """

    prices = { "laptop": 1229, "keyboard": 374, "mouse": 249 }
    return prices.get(product_name, 0.0)

@traceable(run_type="tool")
def apply_discount(price: float, discount_tier: str) -> float:
    """
    Applies a discount on the specified price of the product based
    on the discount tier and returns the price post discount
    """

    discount_percentage = { "bronze": 5, "silver": 10, "gold": 15 }
    price = float(price)
    return round(price * (1 - discount_percentage.get(discount_tier, 0) / 100), 2)


tools = {
    "get_product_price": get_product_price,
    "apply_discount": apply_discount
}

def get_tool_descriptions(tools_dict):
    descriptions = []
    for tool_name, tool_func in tools_dict.items():
        original_function = getattr(tool_func, "__wrapped__", tool_func)
        signature = inspect.signature(original_function)
        docstring = inspect.getdoc(original_function)
        descriptions.append(f"{tool_name}{signature} - {docstring}")

    return "\n".join(descriptions)


tool_descriptions = get_tool_descriptions(tools)
tool_names = ", ".join(tools.keys())

react_prompt = f"""
Strict rules - you must follow these rules exactly:
1. Never guess or assume any product price. You must call get_product_price function to get the product price.
2. Only call apply_discount function after you got the price using get_product_price function and use the same exact value. Don't pass any other value as argument of apply_discount function.
3. Never calculate discounted price yourself, always use the apply_discount tool for that.
4. If the user doesn't specify a discount tier, don't assume the discount tier. Ask the user to provide the discount tier.

Answer the following question as best as you can. You have access to the following tools:

{tool_descriptions}

Use the following format:

Question: The input question you must answer
Thought: You should always think about what to do
Action: The action to take, should be one of [{tool_names}]
Action Input: The input to the action, as comma separated values
Observation: The result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: The final answer to the original input question

Begin!

Question: {{question}}
Thought:"""

@traceable(name="OpenAI chat", run_type="llm")
def openai_chat_traced(model):
    return ChatOpenAI(model=model, stop=["\nObservation"])

@traceable(name="Langchain agent loop")
def run_agent(question: str):
    print(f"Question: {question}")
    print("=" * 50)

    prompt = react_prompt.format(question=question)
    scratchpad = ""

    llm = openai_chat_traced(model=MODEL_NAME)
    for iteration in range(1, MAX_ITERATIONS + 1):
        print(f"\n--- Iteration: {iteration} ---")
        full_prompt = prompt + scratchpad
        response = llm.invoke([{"role": "user", "content": full_prompt}])
        print(f"AI Response:\n{response.content}")

        output = response.content

        final_answer_match = re.search(r"Final Answer:\s*(.+)", output)

        if final_answer_match:
            final_answer = final_answer_match.group(1).strip()
            print(f"Final answer: {final_answer}")
            print("\n" + "="*50)
            return final_answer

        action_match = re.search(r"Action:\s*(.+)", output)
        action_input_match = re.search(r"Action Input:\s*(.+)", output)

        if not action_match or not action_input_match:
            print("[PARSING ERROR]: could not read Action/Action input from LLM output")
            break

        tool_name = action_match.group(1).strip()
        tool_input_raw = action_input_match.group(1).strip()

        raw_args = [x.strip() for x in tool_input_raw.split(",")]
        args = [x.split("=", 1)[-1].strip().strip("'\"") for x in raw_args]

        print(f"[TOOL EXECUTING]: {tool_name}({args})...")

        if (tool_name not in tools):
            observation = f"Error: Tool {tool_name} is not found. Available tools are {list(tool_names.keys())}"
        else:
            observation = str(tools[tool_name](*args))

        print(f"[Tool Result]: {observation}")

        scratchpad += f"{output}\nObservation: {observation}\nThought:"

        print("\n" + "=" * 60)

    print("Error: Max iterations reached without a final answer")



if __name__ == "__main__":
    question = "What is the price of a laptop after applying a silver discount?"
    run_agent(question)
