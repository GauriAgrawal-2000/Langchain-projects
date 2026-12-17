import os

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model

from chef_agent.image_decode import (
    choose_imgage_file,
    image_build_message,
)
from chef_agent.prompt import CHEF_PROMPT, SYSTEM_CHEF_PROMPT
from chef_agent.web_tools import web_search

load_dotenv()


def main() -> None:
    """Pick a photo of ingredients and print a recipe for them."""
    model = init_chat_model(
        model="google_genai:gemini-3.5-flash-lite",
        google_api_key=os.getenv("GEMINI_API_KEY"),
    )
    agent = create_agent(
        model=model, system_prompt=SYSTEM_CHEF_PROMPT, tools=[web_search]
    )

    path = choose_imgage_file()
    message = image_build_message(path, CHEF_PROMPT)

    response = agent.invoke({"messages": [message]})

    print(response["messages"][-1].text)


# Runs main() with `python src/chef_agent/main.py`, but not when this file is imported.
if __name__ == "__main__":
    main()
