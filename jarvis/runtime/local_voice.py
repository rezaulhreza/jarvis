"""The built-in voice: speech-to-text and text-to-speech on this computer.

``jarvis voice setup`` downloads two small models into ``<data dir>/voice/``:
Moonshine base for speech-to-text (English, MIT licence) and Kyutai's Pocket TTS
for speech (CC-BY-4.0), with a few voices from Kyutai's voice set. sherpa-onnx
runs both on the CPU. The engines load on first use and stay in memory.

The ``voice`` extra brings sherpa-onnx and numpy (the engines), PyAV (reads the
WebM and Ogg recordings that browsers and Telegram send) and miniaudio (the
microphone and the speakers in the terminal). Nothing here is imported by the
core until voice is used.
"""

from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import io
import json
import os
import re
import shutil
import struct
import tarfile
import tempfile
import threading
import time
import wave
from array import array
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from .config import data_dir

STT_RATE = 16000  # what Moonshine expects
TTS_RATE = 24000  # what Pocket TTS produces
INSTALL_HINT = "Run: jarvis voice setup"
EXTRA_HINT = "Install it with: pip install 'jarvis-ai-assistant[voice]'"
_RELEASES = "https://github.com/k2-fsa/sherpa-onnx/releases/download"
_VOICES = "https://huggingface.co/kyutai/tts-voices/resolve/323332d33f997de8394f24a193e1a76df720e01a"


class VoiceError(Exception):
    """A plain sentence for the user that says what went wrong and what to do."""


@dataclass(frozen=True)
class Download:
    """One file from the model's official location, pinned by name and checksum."""

    label: str
    url: str
    sha256: str
    size: int
    target: str  # a folder (for an archive) or a file under <data dir>/voice/
    keep: tuple[str, ...] = ()  # for an archive: the files to keep from its top folder

    @property
    def archive(self) -> bool:
        return self.url.endswith(".tar.bz2")


STT = Download(
    "Moonshine base (speech-to-text)",
    f"{_RELEASES}/asr-models/sherpa-onnx-moonshine-base-en-quantized-2026-02-27.tar.bz2",
    "43232c1d13013d37317163baec3135bd771a186a4356f28c889bab453bb0e891", 111266225,
    "moonshine-base-en-2026-02-27", ("encoder_model.ort", "decoder_model_merged.ort", "tokens.txt", "LICENSE"))

TTS = Download(
    "Pocket TTS (text-to-speech)",
    f"{_RELEASES}/tts-models/sherpa-onnx-pocket-tts-int8-2026-01-26.tar.bz2",
    "f4da7c7bd465f7b91e89191487fe90504396a51d6f0bcf94d0787633e2657293", 98337865,
    "pocket-tts-int8-2026-01-26", ("lm_flow.int8.onnx", "lm_main.int8.onnx", "encoder.onnx", "decoder.int8.onnx",
                                   "text_conditioner.onnx", "vocab.json", "token_scores.json", "LICENSE", "README.md"))

# Voices from Kyutai's voice set that may be used for any purpose (CC-BY-4.0).
# Pocket TTS speaks in the voice of a short recording, so each voice is one small WAV file.
VOICES: dict[str, Download] = {
    name: Download(f"Voice {name}", f"{_VOICES}/{path}", sha, size, f"voices/{name}.wav")
    for name, path, sha, size in (
        ("alba", "alba-mackenna/casual.wav", "46264e83cb99115c3d210260e029117566d9c64f20266d10daa78107759ede3e", 958542),
        ("anna", "vctk/p228_023_enhanced.wav", "0a6de25cf12bf1540beb85979f306a92be81fecc051c547c5395e7e5237a3856", 804630),
        ("charles", "vctk/p254_023_enhanced.wav", "6b681a429198f16e378d53bccb08d06939da7b00144a7696111d4f8f76be7756", 639272),
        ("eve", "vctk/p361_023_enhanced.wav", "396e7cbd066b0f3fb6d67fa26e7904076958239d736d4390f15b5fe88feb14cd", 671872),
        ("george", "vctk/p315_023_enhanced.wav", "29a41f93bf5236e5b21501091d7774c255d5f3d4e62fa4f9fdf0a92a793c84ae", 642692),
        ("jane", "vctk/p339_023_enhanced.wav", "2f12e7f155eb3118f55425394f1b049e5b1b67bdc9b3932c8ba4521420aeb84a", 759340),
        ("michael", "vctk/p360_023_enhanced.wav", "b6743e9195e5e3fd34fe9d1633ae93f7ffab787b249e45f6467d7d6f7a6ee6ad", 751140),
    )
}
DEFAULT_VOICE = "alba"


def root() -> Path:
    return data_dir() / "voice"


def catalog() -> list[Download]:
    return [STT, TTS, *VOICES.values()]


def _present(item: Download) -> bool:
    path = root() / item.target
    if item.archive:
        return all((path / name).is_file() for name in item.keep if name not in ("LICENSE", "README.md"))
    return path.is_file()


def missing() -> list[Download]:
    """What ``jarvis voice setup`` still has to download."""
    return [item for item in catalog() if not _present(item)]


def engine_installed() -> bool:
    """True when the ``voice`` extra is installed (the libraries, not the models)."""
    return all(importlib.util.find_spec(name) is not None for name in ("sherpa_onnx", "numpy"))


def installed(what: str) -> bool:
    """The model files for ``stt`` or ``tts`` are on disk (with at least one voice for tts)."""
    if what == "stt":
        return _present(STT)
    return _present(TTS) and bool(voices())


def ready(what: str) -> bool:
    """The built-in ``stt`` or ``tts`` can run now: the libraries and the model files are there."""
    return engine_installed() and installed(what)


def voices() -> list[str]:
    return [name for name, item in VOICES.items() if _present(item)]


def pick_voice(name: Any) -> str:
    """A local voice name: the one asked for when Jarvis has it, else the default."""
    available = voices() or [DEFAULT_VOICE]
    if isinstance(name, str) and name.strip().lower() in available:
        return name.strip().lower()
    return DEFAULT_VOICE if DEFAULT_VOICE in available else available[0]


def not_ready_message(what: str) -> str:
    job = "Speech-to-text" if what == "stt" else "Text-to-speech"
    if not installed(what):
        return f"{job} on this computer is not set up yet. {INSTALL_HINT}"
    return f"{job} on this computer needs the voice extra. {EXTRA_HINT}"


# --- download ---------------------------------------------------------------------


Progress = Callable[[Download, int], None]  # (item, bytes so far)


def download(items: Iterable[Download] | None = None, progress: Progress | None = None, client: Any = None) -> list[Path]:
    """Download, check and unpack each item. A file whose checksum does not match is deleted."""
    import httpx

    folder = root()
    folder.mkdir(parents=True, exist_ok=True)
    own = client is None
    client = client or httpx.Client(timeout=httpx.Timeout(60, connect=15), follow_redirects=True)
    done: list[Path] = []
    try:
        for item in list(items if items is not None else missing()):
            done.append(_fetch(client, item, folder, progress))
    finally:
        if own:
            client.close()
    _write_manifest(folder)
    return done


def _fetch(client: Any, item: Download, folder: Path, progress: Progress | None) -> Path:
    import httpx

    target = folder / item.target
    target.parent.mkdir(parents=True, exist_ok=True)
    handle, temp_name = tempfile.mkstemp(dir=folder, prefix=".download-")
    temp = Path(temp_name)
    digest, received = hashlib.sha256(), 0
    try:
        with os.fdopen(handle, "wb") as out:
            with client.stream("GET", item.url) as response:
                if response.status_code >= 400:
                    raise VoiceError(f"The download of {item.label} failed ({response.status_code}). "
                                     "Try again later, or check your connection.")
                for chunk in response.iter_bytes(1 << 20):
                    out.write(chunk)
                    digest.update(chunk)
                    received += len(chunk)
                    if progress:
                        progress(item, received)
        if digest.hexdigest() != item.sha256:
            raise VoiceError(f"The download of {item.label} does not match its checksum, so Jarvis deleted it. "
                             "Try again. If it fails again, the file changed at its source and Jarvis needs an update.")
        if item.archive:
            _unpack(temp, target, item.keep)
        else:
            temp.replace(target)
    except httpx.HTTPError as exc:
        raise VoiceError(f"The download of {item.label} failed: {exc.__class__.__name__}. Check your connection.") from exc
    finally:
        temp.unlink(missing_ok=True)
    return target


def _unpack(archive: Path, target: Path, keep: tuple[str, ...]) -> None:
    """Take only the named files from the archive's top folder. Nothing else is written."""
    staging = Path(tempfile.mkdtemp(dir=target.parent, prefix=".unpack-"))
    try:
        with tarfile.open(archive, "r:bz2") as tar:
            for member in tar.getmembers():
                parts = Path(member.name).parts
                if len(parts) != 2 or parts[1] not in keep or not member.isfile():
                    continue
                source = tar.extractfile(member)
                if source is None:
                    continue
                with source, open(staging / parts[1], "wb") as out:
                    shutil.copyfileobj(source, out)
        absent = [name for name in keep if not (staging / name).is_file() and name not in ("LICENSE", "README.md")]
        if absent:
            raise VoiceError(f"The download is missing {', '.join(absent)}. Jarvis needs an update.")
        if target.exists():
            shutil.rmtree(target)
        staging.replace(target)
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def _write_manifest(folder: Path) -> None:
    rows = {item.target: {"url": item.url, "sha256": item.sha256} for item in catalog() if _present(item)}
    (folder / "installed.json").write_text(json.dumps(rows, indent=2) + "\n")


def download_size(items: Iterable[Download]) -> int:
    return sum(item.size for item in items)


def disk_size() -> int:
    folder = root()
    return sum(path.stat().st_size for path in folder.rglob("*") if path.is_file()) if folder.exists() else 0


# --- audio formats ----------------------------------------------------------------


def wav_header(rate: int, frames: int | None = None) -> bytes:
    """A 16-bit mono WAV header. With no frame count the sizes say "until the end", for streaming."""
    data = 0xFFFFFFFF - 36 if frames is None else frames * 2
    return (b"RIFF" + struct.pack("<I", min(0xFFFFFFFF, data + 36)) + b"WAVEfmt "
            + struct.pack("<IHHIIHH", 16, 1, 1, rate, rate * 2, 2, 16) + b"data" + struct.pack("<I", data))


def wav_bytes(pcm: bytes, rate: int) -> bytes:
    return wav_header(rate, len(pcm) // 2) + pcm


def finish_wav(data: bytes) -> bytes:
    """Put the real sizes into a streamed WAV, so the file is correct on disk."""
    if data[:4] != b"RIFF" or len(data) < 44:
        return data
    return data[:4] + struct.pack("<I", len(data) - 8) + data[8:40] + struct.pack("<I", len(data) - 44) + data[44:]


def decode(data: bytes, mime: str = "", filename: str = "") -> tuple[bytes, int, int]:
    """Recorded audio as 16-bit PCM: ``(samples, rate, channels)``.

    WAV is read with the standard library. Everything else (WebM and Ogg with Opus from
    browsers and Telegram, MP4, MP3, FLAC) is read with PyAV, which ships its own decoders,
    so no system ffmpeg is needed.
    """
    if data[:4] == b"RIFF":
        try:
            with wave.open(io.BytesIO(data)) as reader:
                if reader.getsampwidth() == 2:
                    return reader.readframes(reader.getnframes()), reader.getframerate(), reader.getnchannels()
        except (wave.Error, EOFError):
            pass  # a WAV format the standard library cannot read, such as 32-bit float: try PyAV
    if importlib.util.find_spec("av") is None:
        kind = mime.split(";")[0] or Path(filename).suffix or "this"
        raise VoiceError(f"Jarvis cannot read {kind} audio without PyAV. Send WAV audio, or install the voice "
                         "extra: pip install 'jarvis-ai-assistant[voice]'")
    import av

    try:
        with av.open(io.BytesIO(data)) as container:
            stream = next((s for s in container.streams if s.type == "audio"), None)
            if stream is None:
                raise VoiceError("The recording has no sound in it.")
            resampler = av.AudioResampler(format="s16", layout="mono", rate=STT_RATE)
            out = bytearray()
            for frame in container.decode(stream):
                for converted in resampler.resample(frame):
                    out += bytes(converted.planes[0])[: converted.samples * 2]
            for converted in resampler.resample(None):
                out += bytes(converted.planes[0])[: converted.samples * 2]
            return bytes(out), STT_RATE, 1
    except av.error.FFmpegError as exc:
        raise VoiceError("Jarvis could not read the recording. Try again, or record in WAV.") from exc


# --- text to speak ----------------------------------------------------------------

_SENTENCE_END = re.compile(r"(?<=[.!?…])[\"')\]]*\s+|\n+")


def speakable(text: str) -> str:
    """Markdown as words to say: no code, links as their text, no list marks or emphasis."""
    text = re.sub(r"```.*?(```|$)", " ", text, flags=re.S)
    text = re.sub(r"`([^`]*)`", r"\1", text)
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"https?://\S+", "the link", text)
    text = re.sub(r"^\s{0,3}(#{1,6}|[-*+]|\d+[.)]|>)\s+", "", text, flags=re.M)
    text = re.sub(r"(\*\*|__|\*|_|~~)(?=\S)(.+?)(?<=\S)\1", r"\2", text)
    text = re.sub(r"^\s*\|.*\|\s*$", " ", text, flags=re.M)  # tables do not read well aloud
    return re.sub(r"[ \t]+", " ", text).strip()


class Sentences:
    """Cuts streaming answer text into sentences as soon as each one ends. Code blocks are skipped."""

    def __init__(self) -> None:
        self.buffer = ""
        self.in_code = False

    def feed(self, delta: str) -> list[str]:
        self.buffer += delta
        out: list[str] = []
        while True:
            if self.in_code:
                end = self.buffer.find("```")
                if end < 0:
                    self.buffer = self.buffer[-2:]  # keep a partial fence
                    return out
                self.buffer, self.in_code = self.buffer[end + 3:], False
                continue
            fence = self.buffer.find("```")
            head = self.buffer if fence < 0 else self.buffer[:fence]
            match = None
            for found in _SENTENCE_END.finditer(head):
                match = found
                break
            if match is not None:
                out += self._clean(head[:match.start()])
                self.buffer = self.buffer[match.end():]
                continue
            if fence >= 0:
                out += self._clean(head)
                self.buffer, self.in_code = self.buffer[fence + 3:], True
                continue
            return out

    def flush(self) -> list[str]:
        rest, self.buffer = ("" if self.in_code else self.buffer), ""
        self.in_code = False
        return self._clean(rest)

    @staticmethod
    def _clean(text: str) -> list[str]:
        said = speakable(text)
        return [said] if re.search(r"\w", said) else []


# --- engines ----------------------------------------------------------------------


class Engine(Protocol):
    """What the rest of Jarvis needs from a voice engine. Tests use a fake one."""

    def transcribe_pcm(self, pcm: bytes, rate: int, channels: int = 1) -> str: ...

    def speak_pcm(self, text: str, voice: str, emit: Callable[[bytes], bool]) -> None: ...


class SherpaEngine:
    """Moonshine and Pocket TTS through sherpa-onnx. Each model loads on first use and stays loaded."""

    def __init__(self, folder: Path | None = None, threads: int | None = None) -> None:
        self.folder = folder or root()
        self.threads = threads or max(1, min(4, (os.cpu_count() or 2) // 2))
        self._lock = threading.Lock()
        self._stt: Any = None
        self._tts: Any = None
        self._voices: dict[str, list[float]] = {}

    def _imports(self) -> tuple[Any, Any]:
        try:
            import numpy
            import sherpa_onnx
        except ImportError as exc:
            raise VoiceError(f"The built-in voice needs the voice extra. {EXTRA_HINT}") from exc
        return numpy, sherpa_onnx

    def load_stt(self) -> Any:
        with self._lock:
            if self._stt is None:
                if not _present(STT):
                    raise VoiceError(not_ready_message("stt"))
                _, sherpa = self._imports()
                path = self.folder / STT.target
                self._stt = sherpa.OfflineRecognizer.from_moonshine_v2(
                    encoder=str(path / "encoder_model.ort"), decoder=str(path / "decoder_model_merged.ort"),
                    tokens=str(path / "tokens.txt"), num_threads=self.threads)
            return self._stt

    def load_tts(self) -> Any:
        with self._lock:
            if self._tts is None:
                if not _present(TTS):
                    raise VoiceError(not_ready_message("tts"))
                _, sherpa = self._imports()
                path = self.folder / TTS.target
                model = sherpa.OfflineTtsModelConfig(pocket=sherpa.OfflineTtsPocketModelConfig(
                    lm_flow=str(path / "lm_flow.int8.onnx"), lm_main=str(path / "lm_main.int8.onnx"),
                    encoder=str(path / "encoder.onnx"), decoder=str(path / "decoder.int8.onnx"),
                    text_conditioner=str(path / "text_conditioner.onnx"), vocab_json=str(path / "vocab.json"),
                    token_scores_json=str(path / "token_scores.json")), num_threads=self.threads)
                self._tts = sherpa.OfflineTts(sherpa.OfflineTtsConfig(model=model, max_num_sentences=1))
            return self._tts

    def _mono(self, pcm: bytes, rate: int, channels: int, target: int) -> Any:
        numpy, _ = self._imports()
        samples = numpy.frombuffer(pcm, dtype="<i2").astype(numpy.float32) / 32768.0
        if channels > 1:
            samples = samples[: len(samples) // channels * channels].reshape(-1, channels).mean(axis=1)
        if rate != target and len(samples):  # resample here: sherpa-onnx would log to the terminal
            length = int(round(len(samples) * target / rate))
            samples = numpy.interp(numpy.linspace(0, len(samples) - 1, length), numpy.arange(len(samples)), samples)
        return samples.astype(numpy.float32)

    def transcribe_pcm(self, pcm: bytes, rate: int, channels: int = 1) -> str:
        recognizer = self.load_stt()
        samples = self._mono(pcm, rate, channels, STT_RATE)
        window = 30 * STT_RATE  # the model is made for short speech, so long audio goes in parts
        words = []
        for start in range(0, max(1, len(samples)), window):
            part = samples[start:start + window]
            if len(part) < STT_RATE // 10:
                continue
            stream = recognizer.create_stream()
            stream.accept_waveform(STT_RATE, part)
            recognizer.decode_stream(stream)
            words.append(stream.result.text.strip())
        return " ".join(word for word in words if word).strip()

    def _voice(self, name: str) -> list[float]:
        if name not in self._voices:
            path = self.folder / VOICES[name].target
            if not path.is_file():
                raise VoiceError(f"The voice {name} is not installed. {INSTALL_HINT}")
            with wave.open(str(path)) as reader:
                pcm, rate, channels = reader.readframes(reader.getnframes()), reader.getframerate(), reader.getnchannels()
            self._voices[name] = self._mono(pcm, rate, channels, TTS_RATE).tolist()
        return self._voices[name]

    def speak_pcm(self, text: str, voice: str, emit: Callable[[bytes], bool]) -> None:
        numpy, sherpa = self._imports()
        tts = self.load_tts()
        config = sherpa.GenerationConfig()
        config.reference_audio = self._voice(pick_voice(voice))
        config.reference_sample_rate = TTS_RATE

        def chunk(samples: Any, _progress: float) -> int:
            pcm = (numpy.clip(numpy.asarray(samples, dtype=numpy.float32), -1, 1) * 32767).astype("<i2").tobytes()
            return 1 if emit(pcm) else 0

        with self._lock:  # one synthesis at a time; sherpa-onnx is not made for parallel calls on one model
            tts.generate(text, config, callback=chunk)


_engine: Engine | None = None
_engine_root: Path | None = None


def engine() -> Engine:
    global _engine, _engine_root
    if _engine is None or (isinstance(_engine, SherpaEngine) and _engine_root != root()):
        _engine, _engine_root = SherpaEngine(), root()
    return _engine


def set_engine(value: Engine | None) -> None:
    """Use another engine (tests), or None to go back to the real one."""
    global _engine, _engine_root
    _engine, _engine_root = value, root() if value else None


# --- the jobs ---------------------------------------------------------------------


async def transcribe(audio: bytes, filename: str = "speech.wav", mime: str = "audio/wav") -> str:
    if not audio:
        raise VoiceError("The recording is empty.")
    pcm, rate, channels = await asyncio.to_thread(decode, audio, mime, filename)
    return await asyncio.to_thread(engine().transcribe_pcm, pcm, rate, channels)


async def speak(text: str, voice: str | None = None) -> AsyncIterator[bytes]:
    """WAV audio for ``text`` (24 kHz, 16-bit, mono), streamed as it is made.

    The first piece holds the WAV header and the first audio, so a failure comes before any
    bytes. The header says the length is unknown; browsers play such a file to its end.
    """
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[bytes | BaseException | None] = asyncio.Queue()
    stopped = threading.Event()

    def emit(pcm: bytes) -> bool:
        if stopped.is_set():
            return False
        loop.call_soon_threadsafe(queue.put_nowait, pcm)
        return True

    def work() -> None:
        try:
            engine().speak_pcm(text, voice or DEFAULT_VOICE, emit)
        except BaseException as exc:  # noqa: BLE001 - handed to the reader, which raises it
            loop.call_soon_threadsafe(queue.put_nowait, exc)
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, None)

    worker = loop.run_in_executor(None, work)
    header = wav_header(TTS_RATE)
    try:
        while True:
            item = await queue.get()
            if item is None:
                break
            if isinstance(item, BaseException):
                raise item
            if header:
                item, header = header + item, b""
            yield item
        if header:
            raise VoiceError("The voice made no sound for that text.")
    finally:
        stopped.set()
        await asyncio.shield(worker)


def selftest(sentence: str = "Jarvis can hear you, and it can speak to you.") -> dict[str, Any]:
    """Speak a sentence with the built-in voice, then transcribe it. Returns what was heard and the timings."""
    voice = engine()
    start = time.perf_counter()
    for load in ("load_stt", "load_tts"):
        if hasattr(voice, load):
            getattr(voice, load)()
    loaded = time.perf_counter() - start
    pieces: list[bytes] = []
    first: list[float] = []
    start = time.perf_counter()

    def emit(pcm: bytes) -> bool:
        if not first:
            first.append(time.perf_counter() - start)
        pieces.append(pcm)
        return True

    voice.speak_pcm(sentence, pick_voice(None), emit)
    spoken = time.perf_counter() - start
    pcm = b"".join(pieces)
    seconds = len(pcm) / 2 / TTS_RATE
    start = time.perf_counter()
    heard = voice.transcribe_pcm(pcm, TTS_RATE)
    errors = word_errors(sentence, heard)
    return {"said": sentence, "heard": heard, "audio_seconds": round(seconds, 2), "load_seconds": round(loaded, 2),
            "first_audio_seconds": round(first[0] if first else spoken, 2), "speak_seconds": round(spoken, 2),
            "transcribe_seconds": round(time.perf_counter() - start, 2), "word_errors": round(errors, 2),
            "match": errors <= 0.25}


def _words(text: str) -> list[str]:
    return re.sub(r"[^a-z0-9 ]+", " ", text.lower()).split()


def word_errors(said: str, heard: str) -> float:
    """The share of words that differ (word error rate), from 0 for a perfect match."""
    expected, got = _words(said), _words(heard)
    row = list(range(len(got) + 1))
    for i in range(1, len(expected) + 1):
        diagonal, row[0] = row[0], i
        for j in range(1, len(got) + 1):
            above = row[j]
            row[j] = min(row[j] + 1, row[j - 1] + 1, diagonal + (expected[i - 1] != got[j - 1]))
            diagonal = above
    return row[len(got)] / max(1, len(expected))


# --- microphone and speakers (terminal) ---------------------------------------------


def _miniaudio() -> Any:
    try:
        import miniaudio
    except ImportError as exc:
        raise VoiceError(f"The microphone and speakers need the voice extra. {EXTRA_HINT}") from exc
    return miniaudio


def _level(samples: array) -> float:
    if not samples:
        return 0.0
    return (sum(value * value for value in samples) / len(samples)) ** 0.5 / 32768.0


class Recorder:
    """Records from the default microphone until the speaker stops talking, or until ``stop()``.

    The end of speech is a second of quiet after some speech. With no speech at all it gives up
    after eight seconds, and it never records more than two minutes.
    """

    def __init__(self, rate: int = STT_RATE, quiet_after: float = 1.0, give_up: float = 8.0, limit: float = 120.0):
        self.rate, self.quiet_after, self.give_up, self.limit = rate, quiet_after, give_up, limit
        self._done = threading.Event()
        self._pcm = bytearray()
        self.heard = False
        self.stopped = False  # the user ended the recording, so it is kept even when it was quiet

    def stop(self) -> None:
        self.stopped = True
        self._done.set()

    def _listen(self) -> Any:
        floor: list[float] = []
        quiet = 0.0
        recorded = 0.0
        while not self._done.is_set():
            samples = yield
            self._pcm += samples.tobytes()
            seconds = len(samples) / self.rate
            recorded += seconds
            level = _level(samples)
            if len(floor) < 3:
                floor.append(level)
            # Three times the room's noise, but never so high that speech from the first moment is missed.
            threshold = min(0.05, max(0.015, 3 * (sum(floor) / len(floor))))
            if level > threshold:
                self.heard, quiet = True, 0.0
            else:
                quiet += seconds
            if (self.heard and quiet + 1e-6 >= self.quiet_after) or (not self.heard and recorded >= self.give_up) \
                    or recorded >= self.limit:
                self._done.set()

    def record_blocking(self) -> bytes:
        miniaudio = _miniaudio()
        try:
            device = miniaudio.CaptureDevice(input_format=miniaudio.SampleFormat.SIGNED16, nchannels=1,
                                             sample_rate=self.rate, buffersize_msec=100, app_name="Jarvis")
        except miniaudio.MiniaudioError as exc:
            raise VoiceError("Jarvis cannot open a microphone. Check that one is connected and that the "
                             "terminal may use it.") from exc
        listener = self._listen()
        next(listener)
        try:
            device.start(listener)
            self._done.wait(self.limit + 1)
        finally:
            device.close()
        return bytes(self._pcm) if self.heard or self.stopped else b""

    async def record(self) -> bytes:
        """16-bit mono PCM at ``self.rate``, or empty bytes when nobody spoke."""
        return await asyncio.to_thread(self.record_blocking)


class Player:
    """Plays 16-bit mono PCM on the default speakers. Audio added while it plays joins the queue."""

    def __init__(self, rate: int = TTS_RATE) -> None:
        self.rate = rate
        self._buffer = bytearray()
        self._lock = threading.Lock()
        self._device: Any = None

    def _feed(self) -> Any:
        frames = yield b""
        while True:
            need = frames * 2
            with self._lock:
                chunk = bytes(self._buffer[:need])
                del self._buffer[:need]
            frames = yield chunk + b"\x00" * (need - len(chunk))

    def play(self, pcm: bytes) -> None:
        if self._device is None:
            miniaudio = _miniaudio()
            try:
                self._device = miniaudio.PlaybackDevice(output_format=miniaudio.SampleFormat.SIGNED16, nchannels=1,
                                                        sample_rate=self.rate, buffersize_msec=100, app_name="Jarvis")
            except miniaudio.MiniaudioError as exc:
                raise VoiceError("Jarvis cannot open the speakers.") from exc
            feed = self._feed()
            next(feed)
            self._device.start(feed)
        with self._lock:
            self._buffer += pcm

    @property
    def playing(self) -> bool:
        with self._lock:
            return bool(self._buffer)

    def clear(self) -> None:
        with self._lock:
            self._buffer.clear()

    def wait(self) -> None:
        while self.playing:
            time.sleep(0.05)
        time.sleep(0.15)  # the device's own buffer

    def close(self) -> None:
        self.clear()
        if self._device is not None:
            self._device.close()
            self._device = None


def to_pcm(audio: bytes, rate: int = TTS_RATE) -> bytes:
    """Speech audio from any route (WAV from the built-in voice, MP3 from a server) as PCM at ``rate``."""
    if audio[:4] == b"RIFF" and audio[20:22] == b"\x01\x00" and audio[22:24] == b"\x01\x00" \
            and struct.unpack("<I", audio[24:28])[0] == rate and audio[34:36] == b"\x10\x00":
        return audio[44:]
    miniaudio = _miniaudio()
    try:
        decoded = miniaudio.decode(audio, output_format=miniaudio.SampleFormat.SIGNED16, nchannels=1, sample_rate=rate)
    except miniaudio.DecodeError as exc:
        raise VoiceError("Jarvis cannot play the audio that the speech server sent.") from exc
    return decoded.samples.tobytes()


class SpokenAnswers:
    """Speaks sentences in order while the answer streams. The next sentence is made while one plays."""

    def __init__(self, synthesize: Callable[[str], Awaitable[bytes]], player: Any = None,
                 on_error: Callable[[str], None] | None = None) -> None:
        self.synthesize = synthesize  # text -> PCM at TTS_RATE
        self.player = player or Player()
        self.on_error = on_error
        self.sentences = Sentences()
        self._queue: asyncio.Queue[str] = asyncio.Queue()
        self._task: asyncio.Task | None = None

    def feed(self, delta: str) -> None:
        for sentence in self.sentences.feed(delta):
            self.say(sentence)

    def finish(self) -> None:
        for sentence in self.sentences.flush():
            self.say(sentence)

    def say(self, sentence: str) -> None:
        self._queue.put_nowait(sentence)
        if self._task is None or self._task.done():
            self._task = asyncio.ensure_future(self._run())

    async def _run(self) -> None:
        while not self._queue.empty():
            sentence = self._queue.get_nowait()
            try:
                pcm = await self.synthesize(sentence)
                if pcm:
                    self.player.play(pcm)
            except VoiceError as exc:
                self.stop()
                if self.on_error:
                    self.on_error(str(exc))
                return

    def stop(self) -> None:
        """Silence now: drop what is queued and what is playing."""
        self.sentences = Sentences()
        while not self._queue.empty():
            self._queue.get_nowait()
        if self._task is not None and not self._task.done():
            self._task.cancel()
        self._task = None
        self.player.clear()

    def close(self) -> None:
        self.stop()
        self.player.close()


__all__ = ["DEFAULT_VOICE", "INSTALL_HINT", "STT", "TTS", "VOICES", "Download", "Engine", "Player", "Recorder",
           "Sentences", "SherpaEngine", "SpokenAnswers", "VoiceError", "catalog", "decode", "download", "engine",
           "engine_installed", "finish_wav", "installed", "missing", "pick_voice", "ready", "selftest", "set_engine",
           "speak", "speakable", "to_pcm", "transcribe", "voices", "wav_bytes", "wav_header"]
