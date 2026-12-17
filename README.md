# LangChain projects

My LangChain learning notes, plus a small project that puts the pieces together.

## Layout

```
Beginner/
  learning/            Standalone examples, one concept per file
    01_models/         Chat models, agents and streaming responses
    02_memory/         Conversation memory with InMemorySaver and thread IDs
    03_multimodal/     Sending images, audio and video to the model
    04_tools/          Giving an agent a web search tool (Tavily)
  src/
    chef_agent/        Project: turns a photo of ingredients into recipes
      main.py          Entry point: builds the agent and runs it
      image_decode.py  Picks an image and packs it into a message
      prompt.py        The chef's system prompt and request
      web_tools.py     The web_search tool the agent can call
```

**`learning/`** holds notes. Each file is self-contained on purpose, so it can be read top to bottom without opening anything else. Some code is repeated across these files, and that's intentional.

**`src/chef_agent/`** is the project. Code here is shared, not repeated: each piece lives in one file, and the others import it.

## Chef agent

Pick a photo of ingredients, and a Gemini agent works out what's in it, searches the web, and suggests recipes.

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python 3.15.

1. Install the dependencies:

   ```bash
   uv sync
   ```

2. Create a `.env` file in this folder with your API keys:

   ```
   GEMINI_API_KEY=...
   TAVILY_API_KEY=...
   OPENAI_API_KEY=...   # only needed for the OpenAI examples
   ```

   `.env` is listed in `.gitignore`, so it is never committed.

## Running

Run the chef agent:

```bash
uv run chef-agent
```

Run a learning example:

```bash
uv run learning/02_memory/in_memory_agent.py
```

## Tools

- **Ruff** formats and lints the code: `uv run ruff format .` and `uv run ruff check .`
- In VS Code, the project settings in `.vscode/settings.json` format files on save.
