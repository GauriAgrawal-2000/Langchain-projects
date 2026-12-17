from typing import Any

from dotenv import load_dotenv
from langchain.tools import tool
from tavily import TavilyClient

load_dotenv()

tavily_client = TavilyClient()


@tool
def web_search(query: str) -> dict[str, Any]:
    """use this tool to search the web for information"""
    print(f"We are working on the {query}")
    return tavily_client.search(query)
