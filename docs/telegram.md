# Telegram

With the Telegram bot, you can use Jarvis from your phone. You send a message to your own bot, and Jarvis answers in the same chat, with the same tools, memory and chats that it has on your computer. The answer appears as it is written. When Jarvis wants to run a command, it asks you with buttons under the message.

The bot runs on your computer and fetches its messages from Telegram. It needs no public address and no open port.

## Safety

The bot can run commands on your computer, so it is private. Nobody can use it until their Telegram user id is on the allow list. When anyone else sends it a message, the bot replies once with that person's user id and does nothing else.

Only the person who started an answer can press its buttons. Approvals follow the permission mode in your settings, as in the other interfaces. In `auto` mode Jarvis asks before it runs a command that changes something. In `bypass` mode it asks nothing, so use `bypass` with the bot only when you trust everyone on the allow list.

## Set it up

1. Run the set-up command:

   ```sh
   jarvis telegram setup
   ```

2. In Telegram, open a chat with @BotFather and send `/newbot`. Follow the steps. BotFather then sends you a token.

3. Paste the token into the set-up command. Jarvis checks it with Telegram and saves it in your settings file. If you set `TELEGRAM_BOT_TOKEN` in the environment instead, Jarvis uses that and saves nothing.

4. Send any message to your new bot from your own Telegram account. The set-up command shows who sent it and asks whether to allow that person. Answer yes.

5. Start the bot:

   ```sh
   jarvis telegram run
   ```

The bot runs until you press Ctrl+C. To see whether a token is set, who is allowed and whether Telegram accepts the token, run `jarvis telegram status`.

To let another person use the bot, ask them to send it a message. The bot replies with their user id. Add it, then restart the bot:

```sh
jarvis telegram allow 123456789
```

To take someone off the list, remove their id from `allowed_users` in the `telegram` section of the settings file.

## Chats

Each Telegram chat is one Jarvis chat. The bot keeps it when you restart the bot, so you can carry on where you stopped. The chat also shows in the web UI and the terminal UI, with the rest of your chats.

New chats work in your home folder. To use another folder, set `cwd` in the `telegram` section of the settings file, or send `/project <path>` in the chat.

When you send a message while Jarvis is still answering, Jarvis reads it before its next step. The Claude and ChatGPT subscriptions run their own loop and cannot take a message in the middle of an answer. With them, the message waits and Jarvis answers it when the current answer is finished.

## Commands

| Command | What it does |
| --- | --- |
| `/new` | Starts a new chat in the same folder. |
| `/stop` | Stops the current answer. What Jarvis wrote so far is kept. |
| `/model` | Shows the model this chat uses and the providers that are ready. |
| `/model provider/model` | Changes the model for this chat, for example `/model ollama/qwen3`. |
| `/undo` | Puts back the last file changes Jarvis made in this chat. |
| `/project <path>` | Works in that folder from now on, in a new chat. Without a path, it lists your recent projects. |
| `/help` | Shows the commands. |

## What you can send

You can send text, photos, documents and voice messages. Jarvis sees a photo as an image, so use a model that can see images. Jarvis reads the text of a document, such as a PDF, a DOCX file or a text file, and adds it to your message. Telegram lets a bot download files up to 20 MB.

Voice messages work with no setting once the built-in voice is installed with `jarvis voice setup` (see [voice](voice.md)). To use a speech server instead, set `voice.stt` in the settings file to a provider and model, for example `groq/whisper-large-v3`. The bot shows you what it heard and answers it. If neither is set up, the bot tells you what to do.

## Keep it running

The bot stops when you close the terminal or restart the computer. To start it each time you log in, let the system run it for you. Use the full path that `which jarvis` prints in place of the example path below. Run `jarvis telegram setup` first, so the token is in the settings file and not in the service file.

### macOS

Save this as `~/Library/LaunchAgents/local.jarvis.telegram.plist`:

```xml
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>
  <string>local.jarvis.telegram</string>
  <key>ProgramArguments</key>
  <array>
    <string>/usr/local/bin/jarvis</string>
    <string>telegram</string>
    <string>run</string>
  </array>
  <key>EnvironmentVariables</key>
  <dict>
    <key>PATH</key>
    <string>/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin</string>
  </dict>
  <key>RunAtLoad</key>
  <true/>
  <key>KeepAlive</key>
  <true/>
  <key>StandardErrorPath</key>
  <string>/tmp/jarvis-telegram.log</string>
</dict>
</plist>
```

Then load it:

```sh
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/local.jarvis.telegram.plist
```

To stop it, run `launchctl bootout gui/$(id -u)/local.jarvis.telegram`.

### Linux

Save this as `~/.config/systemd/user/jarvis-telegram.service`:

```ini
[Unit]
Description=Jarvis Telegram bot
After=network-online.target

[Service]
ExecStart=%h/.local/bin/jarvis telegram run
Restart=on-failure
RestartSec=10

[Install]
WantedBy=default.target
```

Then start it, and start it again at each log-in:

```sh
systemctl --user enable --now jarvis-telegram.service
```

A user service stops when you log out. To keep it running without a log-in, run `loginctl enable-linger $USER` once.

Only one copy of the bot can run at a time. If two copies run, one of them stops with a message that says so.
