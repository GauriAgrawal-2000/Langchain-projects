import os

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.messages import AIMessage, HumanMessage

load_dotenv()

model = init_chat_model(
    model="google_genai:gemini-3.5-flash-lite",
    google_api_key=os.getenv("GEMINI_API_KEY"),
    # temperature=1.0,
)

# response = model.invoke("Tell me a story of 3 friends")

agent = create_agent(model=model)

for token, metadata in agent.stream(
    {
        "messages": [
            HumanMessage(
                content="What is the capital of India? Give only 1 word response"
            ),
            AIMessage(content="New Delhi"),
            HumanMessage(content="Tell me more about it"),
        ]
    },
    stream_mode="messages",
):
    if token.text:
        print(token.text, end="", flush=True)

response = agent.invoke(
    {
        "messages": [
            HumanMessage(
                content="What is the capital of India? Give only 1 word response"
            ),
            AIMessage(content="New Delhi"),
            HumanMessage(content="Tell me more about it"),
        ]
    }
)

print(response["messages"][-1].text)
