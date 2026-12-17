import os

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

load_dotenv()

model = init_chat_model(
    model="google_genai:gemini-3.5-flash-lite",
    google_api_key=os.getenv("GEMINI_API_KEY"),
)

agent = create_agent(model=model, checkpointer=InMemorySaver())

config = {"configurable": {"thread_id": "1"}}

response = agent.invoke(
    {"messages": [HumanMessage(content="My favorite color is Red")]}, config
)

print(response["messages"][-1].text)

response = agent.invoke(
    {"messages": [HumanMessage(content="What is my favorite color?")]}, config
)

print(response["messages"][-1].text)


# A model has no memory of its own. Every invoke is a fresh call. In models_agents.py you worked around that by sending the whole history yourself, HumanMessage → AIMessage → HumanMessage, on every call.
# Without memory, line 26 ("What is my favorite color?") would arrive with no history, and the model would answer "I don't know." InMemorySaver and config make the agent keep that history for you.
# InMemorySaver: where the history is stored (line 16)
# agent = create_agent(model=model, checkpointer=InMemorySaver())
# A checkpointer saves the agent's state, meaning its message list, after every step. InMemorySaver keeps that state in your computer's memory (RAM), in an ordinary Python dictionary.
# Each time you call invoke, the agent:
# loads any saved messages for this conversation,
# adds your new message to them,
# sends the full list to the model,
# saves the updated list, now including the model's reply, for next time.
# The catch: it's held in RAM only, so everything is lost when the script ends. Run the file again and the agent has forgotten your favorite color. That's fine for learning and testing. Real apps use a checkpointer that saves to a database, such as SQLite or Postgres, so conversations survive a restart.
# config: which conversation (line 18)
# config = {"configurable": {"thread_id": "1"}}
# One saver can hold many separate conversations, like separate chats in a messaging app. The thread_id is the name of the conversation you're talking to.
# "configurable" is LangGraph's fixed name for per-call settings. You always nest things inside it.
# "thread_id": "1" means "use conversation number 1". It can be any string, for example "gauri-chat" or a user ID.
# You pass config to both invoke calls (lines 21 and 27), so both messages go into thread "1". That's why the second call can see "My favorite color is Red".
# A quick experiment
# Change the config on line 27 to a different thread:
# {"messages": [HumanMessage(content="What is my favorite color?")]},
# {"configurable": {"thread_id": "2"}},
# Now the agent will say it doesn't know. Thread "2" is a new, empty conversation. It uses the same saver, but its history is separate.
# In short: InMemorySaver is the storage, and thread_id decides which conversation in that storage you read from and write to.
