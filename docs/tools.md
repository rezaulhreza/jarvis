# Files and commands

## What Jarvis can do

Jarvis reads, searches and changes files in your working folder, and runs commands there. The same tools serve every kind of work, whether that is reading a contract, sorting a folder of photos, tidying notes or changing code. This page is about Jarvis's own tools, which local models and API models use. The Claude and ChatGPT subscriptions bring their own tools.

Jarvis reads text files with line numbers, so it can point you to the exact line, and it reads a long file in parts. It also reads images, PDF files and DOCX files. When a file is not where Jarvis looked, it tells you which files in that folder have a similar name.

Jarvis must read a file in the current chat before it can change or overwrite it. If the file changed after that read, because you edited it or a program rewrote it, Jarvis reads it again first, so it never writes over your own changes. A new file needs no read.

An edit replaces exact text and nothing else. The file keeps its line endings, its encoding and its last line break, so the diff shows only the lines Jarvis meant to change. `/undo` puts back the files that Jarvis changed in the last turn. See [using Jarvis](using-jarvis.md#undo).

Jarvis finds files by name, newest first, and searches what they contain. It skips folders such as `node_modules` and `.venv`, and the files that your `.gitignore` names. When [ripgrep](https://github.com/BurntSushi/ripgrep) is installed, searches in a large folder are faster. Without it you get the same results, except that only `.gitignore` files are read, not git's other ignore settings.

Jarvis runs commands in your working folder and shows their output as it arrives. A command that runs too long is stopped, together with every program it started. Jarvis can keep a server or a watcher running in the background, read its new output later and stop it. In auto mode, Jarvis asks before it runs a command that can change something. Commands that only read, such as `ls`, run without a question.

When the working folder is a git repository, Jarvis also follows a few habits. It runs your project's own tests and linter after a change and reports the real result, and it finds those commands in your project files. It commits only when you ask, never pushes or rewrites history unless you ask, and can open or update a pull request with the GitHub CLI.

## How a tool is built

This part is for readers who want to learn how an agent's tools work, or add one of their own.

A tool is a `Tool` in [`jarvis/runtime/tools.py`](../jarvis/runtime/tools.py). It has a name, a description that the model reads, a JSON schema for its arguments, a risk level and an async `run` function. `run` gets the arguments and a `ToolContext` (the working folder, a way to stream output, and the chat's record of reads). It returns a `ToolResult`: text for the model, whether it failed, details for the screen such as a diff, and pictures. The risk decides whether the user is asked first. `safe` tools only read, `edit` tools change files in the working folder, `outside` tools change something elsewhere, `exec` tools run programs, and `connector` tools belong to an MCP server and can do anything. A tool that changes the file in its arguments takes its risk from the path, with `risk_for=change_risk`.

The agent loop in [`jarvis/runtime/agent.py`](../jarvis/runtime/agent.py) calls the tools. It checks each call against the schema, asks for approval when the risk calls for it, saves an undo record before a file changes, and runs your hooks around every call. A tool does not need to know about any of that.

[`jarvis/runtime/file_tools.py`](../jarvis/runtime/file_tools.py) holds the tools that read and change files, and is written to be read. Its comments explain the rules that stop the usual mistakes of a model that cannot see the files. A file is read before it changes. An edit names exact text that occurs once. Every error says what to do next, and a good edit returns the changed lines so the model can check its own work.

[`jarvis/runtime/search_tools.py`](../jarvis/runtime/search_tools.py) shows one way to give the same answer with and without an optional program. Both searches fill one result, and one function decides what the model sees.

A description costs tokens on every request, so each one says what the tool does and the one rule that prevents the usual mistake. A small local model gains most from short descriptions and from error messages it can act on.

To add a tool, write the `run` function, give it a schema and a risk, and add it to `core_tools()`. A tool that needs settings or memory goes in [`jarvis/runtime/services.py`](../jarvis/runtime/services.py) instead. The tests in [`tests/test_file_tools.py`](../tests/test_file_tools.py) show how to test a tool without a model or the network.
