# Browser

Jarvis has two browsers. The Browser pane is a browser for you, next to the chat. Browser Pilot lets Jarvis itself work in web pages in your own Chrome.

## The Browser pane

Open the pane with Cmd+Shift+B on a Mac, or Ctrl+Shift+B. Type a web address or a search in the address bar.

- In the desktop app on macOS, the pane opens any site, with back, forward and reload.
- In the web UI and in the desktop app on Windows and Linux, the pane shows pages on your computer, such as `localhost:5173`. Most other sites do not load inside a pane, so Jarvis opens them in a new tab or window of their own.

### Sign in with your own browser's cookies

In the desktop app on macOS, the pane can use the sign-ins you already have in your own browser. Nothing is copied until you ask.

1. Click the **⋯** button next to the address bar and choose **Import cookies…**.
2. Choose a browser. Jarvis lists the Chromium browsers it finds (Chrome, Brave, Edge, Arc, Vivaldi, Opera), Firefox, and Safari.
3. Tick the sites you want. Nothing is ticked at first. The search field finds a site in a long list.
4. Click **Import**, then **OK** in the window that names the sites.
5. For a Chromium browser, macOS asks you to allow access to "<Browser> Safe Storage" in your keychain. That is expected: the browser keeps its cookies encrypted with this key. Choose **Allow**.

The pane reloads, and you are signed in to those sites there.

- The cookies go only into the pane's own cookie store. Your own browser does not change, and the Jarvis window keeps its own store.
- Jarvis does not send the cookies to its server, write them to a log or a file, or show them to the model or to a tool. A web page in the pane cannot start an import.
- To read the browser's cookie file while the browser runs, Jarvis copies the file into a private temporary folder and deletes the copy as soon as it has read it.
- To sign the pane out again, choose **Clear imported cookies** in the same menu. It deletes the cookies of the sites you imported, after you confirm.
- Safari's cookies are readable only when the app that runs Jarvis has Full Disk Access (System Settings, Privacy & Security).
- Cookies are tied to a browser. A site can sign you out of the copy, for example when it checks the device.

## Browser Pilot

Jarvis can open web pages in the Chrome you already use, read them, and click, type and scroll in them. It does this through Browser Pilot, a separate open-source project made of a Chrome extension and a small bridge program.

### What you get

- Jarvis works in a tab group of its own. It cannot list, read or touch your other tabs.
- Its tabs have a coloured border, a label and a pointer of their own, so you can see what it does.
- It works in your real Chrome, so it is signed in wherever you are. Give it tasks you would give to an assistant at your computer. You can block sites it must never open, such as your bank, in the extension's settings.
- In `auto` mode Jarvis asks before each browser action, until you choose "always allow" for the chat.

### Set up

1. Install the connector support in Jarvis, if you have not done so:

   ```sh
   pip install 'jarvis-ai-assistant[connectors]'
   ```

2. Run this command:

   ```sh
   jarvis browser-use
   ```

   If Browser Pilot is not installed yet, the command tells you what it will download and install, and waits for your yes. If it does not know where to download Browser Pilot from, it asks you to install Browser Pilot by hand from the steps in its README. It then connects Jarvis to Browser Pilot and checks that the connection works.

3. Load the Chrome extension, if you have not done so. Open `chrome://extensions`, switch on **Developer mode**, choose **Load unpacked** and pick the `extension` folder of Browser Pilot. The command shows you the folder when it installed Browser Pilot itself.

Then ask Jarvis to look something up on a website.

On Windows, Browser Pilot has no installer. Start its bridge yourself with `python bridge/bridge.py` in the Browser Pilot folder, then run `jarvis browser-use` again.

#### Options

| Option | What it does |
|---|---|
| `--remove` | Disconnects Browser Pilot from Jarvis. Browser Pilot stays installed. |
| `--port 8791` | Connects to a bridge on another port. `BROWSER_PILOT_PORT` does the same. |
| `--name chrome` | Saves the connection under another name. |
| `BROWSER_PILOT_TOKEN` | Set this before you run the command when your bridge asks for a password. Jarvis keeps it in your settings file, which only your user account can read. |

### Other connectors

Browser Pilot is one MCP server. You can add any other in the same way:

```sh
jarvis connectors add files --command npx --arg=-y --arg @modelcontextprotocol/server-filesystem --arg .
jarvis connectors add remote --url https://example.com/mcp --header "Authorization: Bearer <token>"
jarvis connectors remove files
```

### Limits

- Browser Pilot reads the text of a page. For charts and other pictures, use [computer use](computer-use.md), which sees the screen.
- Chrome does not let extensions work on its own pages, such as `chrome://settings`.
- Text on a web page can try to trick an agent into doing something you did not ask for. Keep `auto` mode, and read what Jarvis asks to do before you allow it.
