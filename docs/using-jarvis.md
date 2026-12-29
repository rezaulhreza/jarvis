# Using Jarvis

## What Jarvis can do

Jarvis is one agent for many kinds of work. Give it a question to research, documents to search, files to put in order or code to write, and it uses the tools that the job needs.

Jarvis searches the web and reads pages. For a search it uses the first of these that you have set: your own SearXNG, a [Tavily](https://tavily.com) API key, or Firecrawl. With none of them it uses a built-in search. Add them in Settings, or set `SEARXNG_URL`, `TAVILY_API_KEY`, or `FIRECRAWL_URL` and `FIRECRAWL_API_KEY`. When Tavily does not answer, for example because the key is wrong or its limit is reached, Jarvis uses another search and says so. Claude, ChatGPT and ACP agents search with their own tools.

It searches your own documents when you add them to the knowledge base. See [skills, knowledge and connectors](skills-and-connectors.md).

Jarvis reads, writes and searches files in your working folder, and runs commands there. It can keep a server or a watcher running in the background while it works on. See [files and commands](tools.md).

With Browser Pilot, Jarvis works in web pages in your own Chrome. See [browser](browser.md). With computer use turned on, it sees your screen and uses the mouse and keyboard in any app. See [computer use](computer-use.md).

Jarvis listens and speaks with a free built-in voice that runs on your computer. See [voice](voice.md). Through any OpenAI-compatible server, local or in the cloud, it can also make images, turn speech into text and read text aloud.

In the web UI, pictures from tools, such as screenshots, show in the chat. Click one to see it full size. You can also preview the files that a chat works with. The sidebar groups your chats by project, and the chats outside a project are under "This computer".

Jarvis works with your Gmail, Calendar, Drive and other Google services. It reads without asking in `auto` mode, and it asks before it sends or changes anything. See [Google Workspace](google.md). With the Telegram bot, you can use Jarvis from your phone. See [Telegram](telegram.md).

## Wake word and camera

In the web UI and the desktop app, you can turn on the wake word in the settings. It is off until you turn it on. While it is on, Jarvis listens for the word on your computer and sends nothing until you say it. Saying the word starts voice mode. The word is "Jarvis" unless you type another one in the same place, or set `wake_word` under `voice` in the settings file. The setting shows only when your browser can recognise speech on your computer.

The camera button in the message box opens a small preview of your camera. Drag it, or move it with the arrow keys, to where you want it. Press Add to put a picture of what the camera sees into your message. In hands-free voice mode, each message that you speak takes a picture. Jarvis sees only the pictures that you send, never the live video.

It uses the tools of any MCP server that you connect.

Jarvis keeps two Markdown notes up to date, one about you and one for itself, and it can search your earlier chats. Each change to the notes shows in the chat, and you can undo it there. `jarvis memory` shows the notes, and you can edit them. [Memory](memory.md) tells how it works and how to turn it off.

After work with several steps, Jarvis can write the procedure down as a skill, and use it again when the same task comes back. You can install skills too.

It can hand a piece of work to a sub-agent, or to several at the same time. When a decision is yours, Jarvis asks you a multiple-choice question and waits. On work with several steps, it keeps a checklist that you can see.

## While Jarvis works

You can send a message while Jarvis works. It reads the message before its next step. With the Claude and ChatGPT subscriptions, the message waits and goes out when the turn ends. Press the Up arrow to take a waiting message back and edit it.

`/side` opens a side chat, which is a copy of the chat where you can ask something without changing the main chat. Each chat has one side chat. `/side` in the side chat takes you back. Side chats do not show in the chat list, and they are deleted with their chat.

Several chats can work at the same time.

## Undo

`/undo` puts back the files that Jarvis changed in the last turn that changed files. Run it again to go back one more turn. A file that Jarvis made in that turn is deleted.

Undo covers the files that Jarvis writes and edits itself. It does not cover changes made by commands, by scripts that Jarvis runs, or by the tools of the Claude and ChatGPT subscriptions. When a file is too large to keep, or changed again after Jarvis wrote it, the undo message says so.

## Rewind

`/rewind`, or Esc twice on an empty message box, lists your earlier messages in the chat. Pick one and the chat goes back to just before it. That message and everything after it leave the conversation, and its text comes back to the message box so you can change it and send it again. When those turns changed files, Jarvis asks whether to put the files back as well, with the same limits as undo. The tokens that the removed messages used still count in `/usage`.

In the web UI, use Edit on one of your messages to do the same. Try again on an answer asks for a new answer to the same message.

## Goals and workflows

`/goal all tests pass` keeps Jarvis working until the goal is met. `/goal clear` removes the goal. Messages that Jarvis sends for a goal show as a note, so you can tell them from your own.

A workflow is a prompt that you save and run by name. Put `release.md` in `~/.jarvis/workflows/` and run it with `/release 1.2`. Jarvis puts what you type after the name in place of `$ARGUMENTS` in the file.

## Your instructions

Jarvis reads `~/.jarvis/JARVIS.md` into every chat, for instructions that apply to all your projects. It also reads `JARVIS.md` in the working folder for that project. When a folder has no `JARVIS.md`, Jarvis uses `AGENTS.md` or `CLAUDE.md`.

## Usage

`jarvis usage`, or `/usage` in a chat, shows the limits that your subscriptions report and the tokens that each model used through Jarvis.

In the web UI, click the context meter to see the tokens of the chat, your subscription limits, what is left and when each limit resets. A local model shows that it costs nothing. The cost in a chat is the one that the provider sends with its answer.

Settings, Usage shows the cost and the tokens over time: by day, by AI, by model and by chat. See [Cost](providers.md#cost) for how the estimates work. A deleted chat is not counted.

## The terminal UI

`Enter` sends a message and `Ctrl+J` adds a new line. `/` opens the commands and `/help` lists them all. `Esc` stops a turn. `Ctrl+O` picks a model and `Ctrl+R` opens an earlier chat.

When Jarvis asks to run a tool, press `y` to allow it once, `a` to always allow it, or `n` to refuse. To copy text, select it with the mouse and press `Ctrl+C`.

```bash
jarvis -c           # continue the last chat in this folder
jarvis sessions     # list earlier chats
jarvis -r <id>      # open one of them
```
