# Computer use

With computer use, Jarvis can see your screen and use the mouse and keyboard in any app. A yellow pointer of its own moves to each place before Jarvis acts there, so you can see where it is about to click.

Computer use is off until you turn it on. In `auto` mode Jarvis asks before it looks at the screen or acts, until you choose "always allow" for the chat.

For web pages, [the browser connector](browser.md) is faster and more exact. Use computer use for desktop apps, and for pages that the browser connector cannot read.

## Turn it on

1. Install the extra packages:

   ```sh
   pip install 'jarvis-ai-assistant[computer]'
   ```

2. Turn computer use on:

   ```sh
   jarvis computer enable
   ```

3. Check the set-up. The check takes one screenshot and reports the permissions. It does not click or type.

   ```sh
   jarvis computer check
   ```

4. Give the permissions that the check asks for. The next section says where.

To turn computer use off again, run `jarvis computer disable`.

Use a model that can see images. A text-only model cannot read the screen.

## Permissions

### macOS

macOS gives these permissions to the app that runs Jarvis. That is your terminal app (for example Terminal or iTerm) when you start Jarvis from a terminal, or the Jarvis app.

1. Open System Settings > Privacy & Security > Screen & System Audio Recording (called Screen Recording before macOS 15) and switch on the app. Jarvis needs this to see the screen.
2. Open System Settings > Privacy & Security > Accessibility and switch on the app. Jarvis needs this to use the mouse and keyboard.
3. Quit the app and open it again.

When a permission is missing, Jarvis tells you which one and where to find it.

### Windows

Windows needs no extra permission. Windows does not let a normal app control an app that runs as administrator, so Jarvis cannot use those windows unless Jarvis also runs as administrator.

### Linux

Computer use works in an X11 session only. If your desktop uses Wayland, choose an Xorg session at the login screen (for example "Ubuntu on Xorg"). Jarvis's pointer needs tkinter, which you install on Debian and Ubuntu with `sudo apt install python3-tk`.

## What Jarvis can do

Jarvis can take a screenshot, click, double-click, right-click, move the pointer, drag, type, press keys and key combinations, scroll and wait. After each action it looks at the screen again before it decides the next step.

## Safety

- Computer use is off until you turn it on.
- In `auto` mode Jarvis asks you first. "Always allow" lasts for the current chat only.
- When you stop the turn, Jarvis stops typing and clicking at once.
- When you move the mouse while Jarvis works, Jarvis pauses and asks you before it goes on. Moving the pointer into a corner of the screen also stops it.
- Jarvis never types into a password field or another field for a secret, such as a PIN or a one-time code. It asks you to type it.
- Jarvis never presses the key combinations in the table below. Each one locks the computer, logs out, shuts down or deletes files for good.

  | System | Key combinations |
  |---|---|
  | macOS | ctrl+cmd+q, cmd+shift+q, cmd+option+shift+q, ctrl+cmd+eject, ctrl+option+cmd+eject, ctrl+eject, cmd+shift+delete, cmd+option+shift+delete, cmd+option+delete |
  | Windows | win+l, ctrl+alt+delete, shift+delete |
  | Linux | super+l, ctrl+alt+l, ctrl+alt+delete, ctrl+alt+backspace, shift+delete |
  | All | the power, sleep and eject keys |

- Jarvis stops after 60 actions in one turn and tells you what is done. To change the number, set `max_actions` under `computer` in the settings file.

## Jarvis's pointer

The pointer appears beside each target just before Jarvis acts, and it disappears after a few seconds. On macOS and Windows it lets your clicks through and does not show in Jarvis's screenshots. On Linux it sits beside the target so that it never covers it. To turn it off, set `pointer: false` under `computer` in the settings file.

## Limits

- Jarvis notices when you move the mouse. It does not notice key presses, so stop the turn if you want to stop it from the keyboard.
- Jarvis uses the main display only.
- On Windows and Linux, Jarvis can type only the characters on the keyboard. It refuses other text, such as accented letters or emoji, with a message. On macOS it can type any text.
- A sub-agent cannot see the screenshots from its own steps.
