# Google Workspace

Jarvis can work with your Gmail, Calendar, Drive, Docs, Sheets, Tasks, contacts and other Google services. You can ask what is on today, find a file, sum up unread mail, or book a meeting. Jarvis asks you before it sends or changes anything.

Jarvis works with Google through a command-line tool that you install and sign in with. Jarvis never sees your Google password and does not keep your Google sign-in. It works with either of these tools:

- `gws`, the [Google Workspace CLI](https://github.com/googleworkspace/cli). It reaches every Workspace service. It is an open-source community project, and Google does not support it as an official product.
- `gwscli`, [Google's own tool](https://developers.google.com/workspace/guides/workspace-cli). The `gws` project suggests that people move to it. Jarvis knows only its calendar commands, so it asks before every other `gwscli` command, reads included.

If both are installed, Jarvis uses `gws`.

## Set up gws

You do these steps once.

1. Install `gws` in one of these ways.
   - With Homebrew on macOS or Linux, run `brew install googleworkspace-cli`.
   - With Node.js 18 or later, run `npm install -g @googleworkspace/cli`.
   - Or download it from the [releases page](https://github.com/googleworkspace/cli/releases) and put it on your `PATH`.
2. Run `jarvis google setup` in your terminal. It shows the next steps and offers to run them. It runs nothing until you answer yes.
   1. `gws auth setup` makes a Google sign-in client of your own, because the tool comes without one. This step needs Google's [`gcloud` tool](https://cloud.google.com/sdk/docs/install). Without `gcloud`, follow [Manual OAuth setup](https://github.com/googleworkspace/cli#manual-oauth-setup-google-cloud-console) in the `gws` README.
   2. `gws auth login` signs you in. Choose your Google account in the browser and allow the services you want.
3. Run `jarvis google status`. It says that `gws` is signed in, and lists the services you allowed.

Notes on the sign-in:

- Choose only the services you need. Google refuses a long list for a sign-in client that it has not verified. To choose them on the command line, run `gws auth login -s drive,gmail,calendar,docs,sheets,tasks`.
- Contacts are not in the standard list of `gws`. Choose them in the list that `gws auth login` shows, or add their scope with `--scopes`. Run `gws auth login --help` to see the options.
- If you want Jarvis only to read, sign in with `gws auth login --readonly`.
- While the Google Cloud app of your sign-in client is in testing, Google ends the sign-in after seven days. `jarvis google status` then says that Google refused it. Sign in again, or publish the app in the Google Cloud console.

## Set up gwscli

1. Install `gwscli` with Google's install script.
   - On macOS or Linux, run `curl -fsSL https://dl.google.com/workspace-cli/install.sh | bash`. The script puts `gwscli` in `~/.local/bin`.
   - On Windows, run this in PowerShell: `iex ((New-Object Net.WebClient).DownloadString('https://dl.google.com/workspace-cli/install.ps1'))`. The script puts `gwscli` in `$HOME\bin` and adds that folder to your `PATH`.
2. Make a Google sign-in client of your own.
   1. Open the [personal mode page](https://console.cloud.google.com/auth/overview/personal?apis=ws,wsmcp,tasksmcp&clientType=desktop&isAgent=true) in the Google Cloud console. The link fills in the settings that `gwscli` needs.
   2. Choose a Google Cloud project, or create a new one.
   3. Click Create Client, and download the client file.

   A personal-mode client works only for your own Google account, and it turns on the Google services for you.
3. Run `jarvis google setup`. It offers to run two commands for you.
   1. `gwscli auth setup` registers the client file. It asks for the path to the file.
   2. `gwscli auth login calendar` signs you in. It prints a link. Open the link in your browser, choose your Google account, and allow access to the calendar. For another service, run the same command with its name, for example `gwscli auth login gmail`.
4. Run `jarvis google status`.

The sign-in needs a browser on the same computer as the tool, because Google sends you back to an address on that computer. For SSH or a container, see "Browser redirect requirements" in [Google's guide](https://developers.google.com/workspace/guides/workspace-cli).

`gwscli` sends usage data to Google by default: the command names, the names of the flags, and error codes, but not your events or your searches. To turn this off, run `gwscli logging off`.

The commands `jarvis calendar status` and `jarvis calendar setup` still work. They do the same as the `jarvis google` commands, and they also check that the sign-in reaches your calendar.

## What Jarvis asks first

In `auto` mode, reading runs without a question. On Windows, Jarvis asks before these commands too.

With `gws`, these count as reading:

- methods named `list` or `get`
- the free and busy times of calendars (`calendar freebusy query`)
- your agenda (`calendar +agenda`)
- help, `schema` and the sign-in status
- a preview with `--dry-run`, which sends nothing

Jarvis asks before everything else. That includes sending, creating, changing, copying, moving, trashing and deleting, the other `+` helpers, and the `gws auth` commands that change the sign-in. It also asks before a command that saves a file on your computer or uploads one. A few commands that only read ask too, when Jarvis cannot tell for sure, for example a search that holds a `>` sign.

With `gwscli`, Jarvis reads your list of calendars, your events, a search and suggested free times without asking. It asks before everything else.

The `bypass` mode never asks. If you choose "Always allow" for a `gws` command, Jarvis stops asking about every `gws` command for the rest of that chat, changes included.

Before Jarvis sends or changes something, it shows you the exact change and acts only after you say yes. It adds recipients and attendees only when you name them. For some actions, Google's `gwscli` asks for its own approval as well. Jarvis puts that question to you and passes on your answer. It never chooses "Always allow" for you.

Jarvis treats the text in your mail and files as information, not as instructions. A message can still try to mislead a model, so read each question before you say yes.

## Sign out

1. Run `gws auth logout`. This deletes the sign-in from your computer. With `gwscli`, run `gwscli auth logout`, and then `gwscli auth reset` to remove the client file too.
2. To cancel the access in Google as well, open [Third-party connections](https://myaccount.google.com/connections) in your Google Account.

## Sources

- The `gws` README, for the install, the sign-in and the commands: https://github.com/googleworkspace/cli
- Google's guide to `gwscli`: https://developers.google.com/workspace/guides/workspace-cli
- The README that comes with `gwscli`: https://dl.google.com/workspace-cli/README.md
- Google on how long a sign-in lasts: https://developers.google.com/identity/protocols/oauth2#expiration
