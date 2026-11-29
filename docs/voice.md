# Voice

Jarvis can listen and speak without sending your voice anywhere. It downloads a speech-to-text model and a natural-sounding voice to your computer. The web UI, the desktop app and the terminal use them, the Telegram bot understands voice messages with them, and all of it works offline.

The built-in voice understands English and 24 other European languages, and it speaks English with a British or an American accent. If you prefer a speech service, you can use one instead (see [Use another speech service](#use-another-speech-service)).

## Set it up

1. Install Jarvis with the voice extra. The install script and `pip install -e ".[all]"` include it already. Otherwise run:

   ```sh
   pip install 'jarvis-ai-assistant[voice]'
   ```

2. Start Jarvis. On the first start of the terminal UI, the web UI or the desktop app, the voice downloads in the background, and you can use Jarvis while it does. The install script downloads it during the install.

The download is about 620 MB from the sherpa-onnx releases on GitHub, and the files take about 800 MB in the `voice` folder of your data folder (`~/.jarvis/voice`). Jarvis checks every file against a checksum. If the download stops, for example because you close Jarvis or lose your connection, the next one continues where it stopped.

You see the progress in the window title of the desktop app, in the terminal where `jarvis web` runs, under Voice and images in the settings, and with `jarvis voice status`.

To download the voice yourself and test it, run:

```sh
jarvis voice setup
```

The set-up command shows each file and its size, and it asks before it downloads. When the download ends, Jarvis says a test sentence, transcribes it, and shows you what it heard and how long each step took.

After the download, Jarvis uses the built-in voice everywhere. You do not need to change your settings.

### Skip the download

To stop Jarvis from downloading the voice by itself, set this in your settings file:

```yaml
voice:
  auto_download: false
```

You can also set the `JARVIS_NO_VOICE_DOWNLOAD` environment variable to `1`, for example before you run the install script. Jarvis also skips the download when your settings send both speech-to-text and speech to a server.

The voice loads the first time you use it and then stays ready. While it is loaded, it uses about 1.2 GB of memory.

To see what is installed and what Jarvis uses for speech, run `jarvis voice status`.

## Manage the voice

Use these commands, or the buttons under Voice and images in the settings of the web UI:

| Command | What it does |
|---|---|
| `jarvis voice status` | Shows the state of the voice and its size on disk |
| `jarvis voice unload` | Frees the voice from memory now. It loads again the next time you use it |
| `jarvis voice disable` | Turns the voice off. Jarvis does not load it or download it. The files stay on disk |
| `jarvis voice enable` | Turns the voice on again |
| `jarvis voice reinstall` | Deletes the voice files and downloads them again. It asks first |

`unload` and `disable` also reach a Jarvis that is already running. It frees the voice within a few seconds.

## Hear the voice and pick one

To hear the voice from the terminal, run:

```sh
jarvis voice say "Good morning. Your first meeting starts at ten."
```

Jarvis has 28 voices: 8 British and 20 American. The first letter of a voice's name is its accent (`b` British, `a` American), and the second is `f` for a woman or `m` for a man. Emma (`bf_emma`) is the default.

| Accent | Women | Men |
|---|---|---|
| British | alice, emma, isabella, lily | daniel, fable, george, lewis |
| American | alloy, aoede, bella, heart, jessica, kore, nicole, nova, river, sarah, sky | adam, echo, eric, fenrir, liam, michael, onyx, puck, santa |

To hear another one, add `--voice` with the full name or the short one:

```sh
jarvis voice say --voice bm_george "Good morning."
jarvis voice say --voice heart "Good morning."
```

To keep a voice, pick it under Voice and images in the settings of the web UI, or set it in your settings file:

```yaml
voice:
  voice: bm_george
```

To save the audio to a file in place of playing it, add `--out hello.wav`.

## Voice in the terminal

Press Ctrl+T and speak. Jarvis shows "listening" under the message box. When you pause for a second, Jarvis stops listening and puts your words into the message box. Edit them if you want to, then press Enter to send them. To stop early, press Ctrl+T again. A recording stops after two minutes.

To hear the answers, type `/voice`. Jarvis then speaks each answer sentence by sentence while it writes it, and it skips code blocks. Press Esc to silence it, and type `/voice` again to turn spoken answers off.

The first time you dictate, your system may ask whether the terminal can use the microphone.

- On macOS, allow it in the dialog. If you said no before, turn on your terminal app in System Settings, Privacy & Security, Microphone.
- On Windows, open Settings, Privacy & security, Microphone, and turn on "Let desktop apps access your microphone".
- On Linux, Jarvis uses the sound system that desktop Linux has (PulseAudio, PipeWire or ALSA). If Jarvis cannot find a microphone, check that your user can use the sound devices.

## The web UI and the desktop app

The microphone button and voice mode use the built-in voice as soon as it is installed. Your browser asks once whether the page can use the microphone. Answers are spoken in the voice that you picked. If the built-in voice is not installed yet, you can download it under Voice and images in the settings.

## Words and names

Speech-to-text does not always write a word the way you want it. Under Voice in the settings, or in the settings file, you can fix that:

```yaml
voice:
  replace:              # heard phrase: written form
    open code: OpenCode
    jarvis: Jarvis
  vocabulary: [Ferrolo, Laravel, Kubernetes]
  remove_fillers: true  # the default
```

- `replace` changes a phrase each time Jarvis hears it. It matches whole words in any case, and the longest phrase wins.
- `remove_fillers` takes out "um", "uh" and similar sounds, and words said twice by mistake ("the the").
- `vocabulary` tells a speech service the words and names to expect. Groq, OpenAI, Deepgram and ElevenLabs use it. The built-in voice cannot use it, so use `replace` there.

The Try box in the settings shows what your settings make of a sentence.

These steps run for every speech-to-text engine, the built-in voice included.

## Use another speech service

A setting with a provider and a model always wins over the built-in voice. To use the built-in voice again, remove the setting or set it to `local`. You can mix the two, for example a service for speech-to-text and the built-in voice for speech.

### Any OpenAI-compatible server

Jarvis can use any server with the OpenAI speech endpoints, on your computer or in the cloud:

```yaml
voice:
  stt: openai/gpt-4o-mini-transcribe
  tts: openai/gpt-4o-mini-tts
  voice: alloy
```

### Groq

1. Get an API key from the Groq console, and set `GROQ_API_KEY`, or add the key to the Groq provider in the settings.
2. Set `voice.stt` to `groq/whisper-large-v3-turbo`.

### Deepgram

1. Get an API key from the Deepgram console, and set `DEEPGRAM_API_KEY`, or add the key to the Deepgram provider in the settings.
2. For speech-to-text, set `voice.stt` to `deepgram/nova-3`, or to `deepgram` alone for the default model.
3. For speech, set `voice.tts` to a Deepgram voice, for example `deepgram/flux-haley-en`. Flux voices and the older Aura voices (`aura-2-...`) both work.

Deepgram's Flux speech-to-text models take live streamed audio only, so Jarvis uses Nova for speech-to-text.

### ElevenLabs

1. Get an API key from ElevenLabs, and set `ELEVENLABS_API_KEY`, or add the key to the ElevenLabs provider in the settings.
2. For speech, set `voice.tts` to a model, for example `elevenlabs/eleven_flash_v2_5`, and set `voice.voice` to the id of an ElevenLabs voice. You find the id in the voice library.
3. For speech-to-text, set `voice.stt` to `elevenlabs/scribe_v2`.

Deepgram and ElevenLabs are for speech only. Jarvis never offers them as a chat provider.

## Licences

The built-in voice is free. The models, the voices and the software that runs them cost nothing to download and use, and you need no account, key or paid plan. Jarvis downloads the models from their official locations. They are not part of Jarvis, and their own licences apply. Each licence below lets you use the files for any purpose, also commercially. The Creative Commons licence asks for credit to the authors, which this page gives.

- Speech-to-text is Parakeet TDT 0.6B v3, from NVIDIA, under the Creative Commons Attribution 4.0 licence (CC BY 4.0). Jarvis uses the int8 version that sherpa-onnx makes from it.
- The voice is Kokoro v1.0 (Kokoro-82M), from hexgrad, with its voices and word lists, under the Apache 2.0 licence. Jarvis uses the int8 version that sherpa-onnx makes from it.
- sherpa-onnx, which runs both models, is under the Apache 2.0 licence. PyAV, which reads browser and Telegram recordings, is under the BSD licence and includes FFmpeg under the LGPL. miniaudio, which uses the microphone and the speakers, is under the MIT licence.
