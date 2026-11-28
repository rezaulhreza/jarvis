---
name: google-calendar
description: Read and change the user's Google Calendar with gwscli, the Google Workspace command-line tool. Use it for the agenda, events in a date range, searching events, finding a free time, and creating, changing or deleting an event.
---

# Google Calendar through gwscli

`gwscli` is Google's own Workspace command-line tool. The user installs it and signs in with it. Jarvis never holds the Google sign-in. Commands that return events print JSON.

## The commands

These only read. In auto mode they run without a question.

```bash
gwscli calendar list_calendars
gwscli calendar list_events
gwscli calendar get_event
gwscli calendar search_events
gwscli calendar suggest_time
```

These change the calendar, and the user is always asked first.

```bash
gwscli calendar create_event
gwscli calendar update_event
gwscli calendar respond_to_event
gwscli calendar delete_event
```

Google changes the flags of these commands from release to release. Before you use a command for the first time in a chat, read its flags and output with `gwscli calendar <command> --help`. For the full output fields, run `gwscli calendar <command> --schema`. Both print text and call nothing. Never guess a flag.

## Rules

1. Always pass full dates and times with a time zone offset, for example `2026-03-02T09:00:00+00:00`. Never pass a bare time or a word such as "tomorrow". Work out the date from today's date and say it back to the user.
2. Read before you change. Get the event with `get_event` and check that it is the one the user means.
3. Before you create, change, answer or delete an event, show the user the title, the calendar, the start and end with the time zone, and any attendees. Wait for a clear yes. One yes covers one change.
4. Add attendees only when the user names them, because Google can email them.
5. After a change, show what Google returned: the title, the times and the link.

## When gwscli stops to ask

For some actions, such as deleting, Google asks for approval itself. The command then prints a question like `Allow this app to use delete_event?` with the choices Allow once and Don't allow. Jarvis gives commands no keyboard input, so the command stops. Ask the user that question in the chat. Then run the same command again with their answer piped in, `ALLOW_ONCE` for yes or `DENY_ONCE` for no:

```bash
echo ALLOW_ONCE | gwscli calendar delete_event <the same flags>
```

Send `ALLOW_ONCE` only after the user said yes to this exact change. Never send `ALLOW_TOOL_ALWAYS`.

## When something fails

If the error is about the sign-in, a missing scope or a token, stop. Tell the user to run `jarvis calendar setup` in their own terminal. Never run `gwscli auth login` or `gwscli auth setup` yourself, because they wait for the user's browser and keyboard.

If the error says that a service is not enabled, give the user the message as it is. They turn the service on in their Google Cloud project.
