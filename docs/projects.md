# Projects

A project is a folder on your computer. Every chat works in one folder, where Jarvis reads files, changes them and runs commands. When you open a folder as a project, its chats stay together and you can come back to the work later.

Jarvis remembers the folders you open. A folder that one of your chats works in is a project too. Jarvis adds nothing to the folder itself, and the list is kept in `~/.jarvis/projects.json`.

When the folder is a git repository, Jarvis shows its current branch. When the folder has a `JARVIS.md`, `AGENTS.md` or `CLAUDE.md` file, Jarvis follows the instructions in it.

## In the terminal

Start Jarvis in the folder, or give the folder with `-C` (or `--cwd`):

```bash
cd ~/code/my-app && jarvis
jarvis -C ~/code/my-app
jarvis -C ~/code/my-app -p "What does this project do?"
```

In the terminal UI, type `/project` to pick one of your projects, or `/project <path>` to open a folder. Jarvis then starts a new chat in that folder. The first line of a new chat shows the project and its branch.

`jarvis projects` lists your projects with their branch, the number of chats and when you last used each one.

## In the web UI and the desktop app

Open a project from the home screen and choose its folder. Then start a chat there, or open one of its earlier chats. The desktop app shows your system's own folder dialog.

When you remove a project, it leaves the list and nothing else changes. Its chats and the folder stay as they are, and the project comes back with its chats when you open the folder again.
