# Memory

Jarvis remembers things about you between chats. It keeps them in two short notes, and you can read, change or delete every line.

- **About you** (`memory/USER.md`): your name, your preferences, your projects.
- **Jarvis's notes** (`memory/MEMORY.md`): what Jarvis learned while it worked, such as facts about your computer or a lesson from a mistake.

Each line is one short fact. Both notes go into every chat, so they stay small on purpose.

## How Jarvis saves

Jarvis saves in two ways.

1. **During a chat.** When you tell Jarvis something that stays true, it saves it at once. If a saved line is out of date, Jarvis changes that line instead of adding a second one.
2. **In a review.** Every 10 of your messages, Jarvis reads the chat again and looks for what it missed. It does the same before it summarises a long chat. A review can add lines and correct lines. It never deletes a line.

Jarvis does not save passwords, keys or the task of the moment. It does not save a fact that it already has, and it does not save a line that gives it instructions.

The review uses the fast model when you set one (`chat.fast`), else the chat model. It runs after the answer, so you never wait for it.

## See what was saved, and undo it

Each change shows in the chat as a short line, for example "Saved to memory (about you): Lives in York."

- In the web UI and the desktop app, press **Undo** on the line.
- In the terminal UI, type `/memory undo`. It takes back the most recent change from this chat.
- To see everything, type `/memory`, run `jarvis memory`, or open **Settings → Memory**. You can edit the notes there.

Jarvis keeps a list of the most recent changes in `memory/changes.jsonl`. Each one records what changed, which chat it came from, and whether the chat itself or the review made it.

## When a change takes effect

A chat reads the notes once, when it starts. A line saved during the chat is already known to that chat, because it is in the conversation. A new chat reads the notes again, with everything saved so far.

This keeps the start of the prompt the same for the whole chat. A local model does not have to read the whole prompt again after each change, and a provider with a prompt cache keeps it. A change you make in Settings shows in your next chat.

## Turn it off

Automatic memory is on by default. To turn it off, add this to your settings file:

```yaml
memory:
  auto: false
```

With `auto: false`, Jarvis saves only when you ask, for example "remember that I use Fish" or `/remember` in the terminal UI. There is no review.

To keep saving during chats but stop the review, set `review_every: 0`. To review more or less often, set another number of messages:

```yaml
memory:
  review_every: 20
```

## Limits

- One line holds at most 240 characters.
- "About you" holds at most 4,000 characters, and Jarvis's notes at most 6,000.
- When a note is full, Jarvis must shorten or remove lines before it can add one. A review skips what does not fit.
