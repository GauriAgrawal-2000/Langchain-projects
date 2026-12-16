import os
from typing import Any

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.messages import HumanMessage
from langchain.tools import tool
from tavily import TavilyClient

load_dotenv()

tavilyClient = TavilyClient()


@tool
def web_search(query: str) -> dict[str, Any]:
    """use this tool to search the web for information"""
    print(f"We are working on the {query}")
    return tavilyClient.search(query)


model = init_chat_model(
    model="google_genai:gemini-3.5-flash-lite",
    google_api_key=os.getenv("GEMINI_API_KEY"),
)

agent = create_agent(model=model, tools=[web_search])

response = agent.invoke(
    {
        "messages": [
            HumanMessage(
                content="What is the news around Gautam Gambhir getting roasted in an award show. Give answer in 5 points of 1 to 2 phrases each."
            )
        ],
    }
)

print("This is the last message of AI")
print(response["messages"][-1].text)

print("----------------This is the entire message--------------------")
print(response["messages"])
