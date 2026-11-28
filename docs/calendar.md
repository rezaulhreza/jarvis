# Google Calendar

Jarvis can read your Google Calendar and add, change or delete events for you. You can ask what is on today, find a free hour next week, or book a meeting. Jarvis asks you before it changes anything.

Jarvis works with your calendar through `gwscli`, Google's own command-line tool for Google Workspace. You install `gwscli` and sign in with it. Jarvis never sees your Google password and does not keep your Google sign-in.

`gwscli` sends usage data to Google by default: the command names, the names of the flags, and error codes, but not your events or your searches. To turn this off, run `gwscli logging off`.

## Set it up

You do these steps once.

1. Install `gwscli` with Google's install script.
   - On macOS or Linux, run `curl -fsSL https://dl.google.com/workspace-cli/install.sh | bash`. The script puts `gwscli` in `~/.local/bin`.
   - On Windows, run this in PowerShell: `iex ((New-Object Net.WebClient).DownloadString('https://dl.google.com/workspace-cli/install.ps1'))`. The script puts `gwscli` in `$HOME\bin` and adds that folder to your `PATH`.
   - To install by hand instead, follow the manual steps in [Google's guide](https://developers.google.com/workspace/guides/workspace-cli).

   Run `gwscli version` to check that it works.
2. Make a Google sign-in client of your own. Google asks for this because the tool comes without one.
   1. Open the [personal mode page](https://console.cloud.google.com/auth/overview/personal?apis=ws,wsmcp,tasksmcp&clientType=desktop&isAgent=true) in the Google Cloud console. The link fills in the settings that `gwscli` needs.
   2. Choose a Google Cloud project, or create a new one.
   3. Click Create Client, and download the client file.

   A personal-mode client works only for your own Google account, and it turns on the Google services for you. If your organisation does not let you create projects, choose a project you already have, or ask your administrator.
3. Run `jarvis calendar setup` in your terminal. It offers to run two `gwscli` commands for you, and you answer yes or no to each.
   1. `gwscli auth setup` registers the client file. It asks for the path to the file you downloaded, then asks you to confirm with Y.
   2. `gwscli auth login calendar` signs you in. It prints a link. Open the link in your browser, choose your Google account, and allow access to the calendar.
4. Run `jarvis calendar status`. It says that `gwscli` is signed in with access to the calendar.

If you want Jarvis only to read your calendar, sign in with `gwscli auth login calendar --bundle=readonly` instead. Jarvis then cannot add or change events.

The sign-in needs a browser on the same computer as `gwscli`, because Google sends you back to an address on that computer. Over SSH or in a container, see "Browser redirect requirements" in [Google's guide](https://developers.google.com/workspace/guides/workspace-cli).

## What Jarvis asks first

Reading your calendar runs without a question in `auto` mode: your list of calendars, the events in a date range, one event, a search, and suggested free times. On Windows, Jarvis asks before these commands too.

Jarvis asks before every change. Before it adds, changes, answers or deletes an event, it shows you the title, the calendar, the start and end with the time zone, and anyone it will invite. It acts only after you say yes, and one yes covers one change. Google can email the people on an event, so Jarvis adds people only when you name them.

For some actions, such as deleting, Google asks for its own approval as well. Jarvis puts Google's question to you and passes on your answer. It never chooses "Always allow" for you.

If the sign-in stops working, run `jarvis calendar setup` again.

## Mail, files and documents

The same `gwscli` sign-in can also reach Gmail, Drive, Docs, Sheets, Tasks and more. You give access to each service when you sign in, for example `gwscli auth login gmail`. Jarvis has no skills for those services yet. A skill for one of them goes in its own folder beside `config/skills/google-calendar/`; see [EXTENDING.md](../EXTENDING.md). Google also ships skills inside `gwscli`. To give them to Jarvis, run `gwscli skills install --dir ~/.jarvis/skills`.

## Sign out

1. Run `gwscli auth logout`. This cancels the sign-in with Google and deletes it from your computer.
2. To remove the client file from `gwscli` as well, run `gwscli auth reset`.
3. To check which apps can reach your Google account, open [Third-party connections](https://myaccount.google.com/connections) in your Google Account.

## Why gwscli and not gws

Hermes Agent, which gave us the idea, uses `gws`, an older community tool. The `gws` project now points people to `gwscli`, and Google asks people who use `gws` to move to it. Jarvis uses `gwscli` from the start.

## Sources

- Google's guide to `gwscli`, for the install, the sign-in, the calendar commands, the approval prompts and the usage data: https://developers.google.com/workspace/guides/workspace-cli
- The README that comes with `gwscli`, for signing out and the output format: https://dl.google.com/workspace-cli/README.md
- The `gws` README, on moving to `gwscli`: https://github.com/googleworkspace/cli
- How Hermes Agent uses `gws`: https://github.com/NousResearch/hermes-agent/tree/main/skills/productivity/google-workspace
