"""Text as Kokoro phonemes, for the built-in voice.

sherpa-onnx can read Kokoro's word list itself, but it drops each word that is not in the list
without a sound, so "Jarvis" or "GitHub" would be skipped. Jarvis looks the words up here and
gives the model phonemes. Numbers, money, times and symbols become words first. A word that is
not in the list is tried with a common ending, in capital parts ("OpenCode"), as two words of
the list ("github"), spelt when it is short and in capitals ("API"), and else read by simple
letter rules.

The word lists come with the model: ``lexicon-gb-en.txt`` for the British voices and
``lexicon-us-en.txt`` for the American ones.
"""

from __future__ import annotations

import re
from pathlib import Path

_PIECE_LIMIT = 400  # Kokoro reads about 500 sounds at once; a longer sentence is cut at a space
_VOWEL_SOUNDS = set("aeiouAIOQWYæɑɐɒɔəɚɛɜɪʊʌᵊ")

_ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
         "sixteen seventeen eighteen nineteen").split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
_SCALES = ((10 ** 12, "trillion"), (10 ** 9, "billion"), (10 ** 6, "million"), (1000, "thousand"))
_ORDINALS = {"one": "first", "two": "second", "three": "third", "five": "fifth", "eight": "eighth", "nine": "ninth",
             "twelve": "twelfth"}
_MONEY = {"£": ("pound", "pence", "penny"), "$": ("dollar", "cents", "cent"), "€": ("euro", "cents", "cent")}


def number_words(number: int, british: bool = True) -> str:
    """A whole number in words: 105 is "one hundred and five" in British English, "one hundred five" in American."""
    if number < 0:
        return "minus " + number_words(-number, british)
    if number < 20:
        return _ONES[number]
    if number < 100:
        return _TENS[number // 10] + ("" if number % 10 == 0 else "-" + _ONES[number % 10])
    if number < 1000:
        rest = number % 100
        joiner = " and " if british else " "
        return _ONES[number // 100] + " hundred" + ("" if rest == 0 else joiner + number_words(rest, british))
    for size, name in _SCALES:
        if number >= size:
            head, rest = divmod(number, size)
            tail = "" if rest == 0 else (" and " if british and rest < 100 else " ") + number_words(rest, british)
            return f"{number_words(head, british)} {name}{tail}"
    return str(number)


def _decimal_words(text: str, british: bool) -> str:
    whole, _, fraction = text.partition(".")
    said = number_words(int(whole), british) if whole else "zero"
    return said + (" point " + " ".join(_ONES[int(digit)] for digit in fraction) if fraction else "")


def _ordinal(number: int, british: bool) -> str:
    words = number_words(number, british)
    head, _, last = words.rpartition(" ") if " " in words else ("", "", words)
    stem, dash, unit = last.rpartition("-")
    unit = unit or last
    if unit in _ORDINALS:
        said = _ORDINALS[unit]
    elif unit.endswith("y"):
        said = unit[:-1] + "ieth"
    else:
        said = unit + "th"
    return (head + " " if head else "") + (stem + dash if dash else "") + said


def _money(match: re.Match, british: bool) -> str:
    unit, small_plural, small_one = _MONEY[match.group(1)]
    whole, cents, scale = match.group(2), match.group(3), match.group(4)
    scale = {"k": "thousand", "m": "million", "bn": "billion"}.get((scale or "").lower(), scale or "")
    if scale:
        amount = _decimal_words(whole + (f".{cents}" if cents else ""), british)
        return f"{amount} {scale} {unit}s"
    value = int(whole)
    said = f"{number_words(value, british)} {unit}{'' if value == 1 else 's'}"
    if cents and int(cents):
        said += f" {number_words(int(cents), british)} {small_one if int(cents) == 1 else small_plural}"
    return said


def _time(match: re.Match, british: bool) -> str:
    hour, minute = int(match.group(1)), match.group(2)
    if minute == "00":
        return f"{number_words(hour, british)} o'clock"
    spoken = "oh " + _ONES[int(minute[1])] if minute.startswith("0") else number_words(int(minute), british)
    return f"{number_words(hour, british)} {spoken}"


def normalised(text: str, british: bool = True) -> str:
    """The text with numbers, money, times and symbols as words, ready to look up word by word."""
    for old, new in (("’", "'"), ("‘", "'"), ("“", '"'), ("”", '"'), ("…", "."), (" — ", ", "), (" – ", ", "),
                     ("—", ", "), ("e.g.", "for example"), ("i.e.", "that is"), ("etc.", "et cetera")):
        text = text.replace(old, new)
    text = re.sub(r"https?://|www\.", "", text)
    text = re.sub(r"([A-Za-z])\.(?=[A-Za-z]{2,})", r"\1 dot ", text)  # github.com, not the end of a sentence
    text = re.sub(r"(\d),(?=\d{3}\b)", r"\1", text)
    text = re.sub(r"([£$€])(\d+)(?:\.(\d{2}))?\s?(k|m|bn|million|billion)?\b", lambda m: _money(m, british), text)
    text = re.sub(r"(\d+(?:\.\d+)?)\s?%", r"\1 " + ("per cent" if british else "percent"), text)
    text = re.sub(r"\b(\d+)(?:st|nd|rd|th)\b", lambda m: _ordinal(int(m.group(1)), british), text)
    text = re.sub(r"\b(\d{1,2}):(\d{2})\b", lambda m: _time(m, british), text)
    for old, new in (("&", " and "), ("%", " per cent " if british else " percent "), ("+", " plus "),
                     ("=", " equals "), ("@", " at "), ("#", " number "), ("/", " "), ("_", " ")):
        text = text.replace(old, new)
    text = re.sub(r"([A-Za-z])(?=\d)|(\d)(?=[A-Za-z])", lambda m: (m.group(1) or m.group(2)) + " ", text)
    text = re.sub(r"\d+(?:\.\d+)?", lambda m: _decimal_words(m.group(0), british), text)
    return re.sub(r" {2,}", " ", text)


def capital_parts(word: str) -> list[str]:
    """A word cut where its capitals start a new part: OpenCode is Open and Code, JSONParser is JSON and Parser."""
    return re.findall(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z']+|[A-Z]+", word) or [word]


class Phonemes:
    """Kokoro phonemes for English text, with one accent's word list."""

    def __init__(self, lexicon: dict[str, str], british: bool = True, tokens: set[str] | None = None) -> None:
        self.lexicon = lexicon
        self.british = british
        self.tokens = tokens  # the symbols the model knows; others are left out

    @classmethod
    def load(cls, folder: Path, british: bool) -> Phonemes:
        lexicon: dict[str, str] = {}
        name = "lexicon-gb-en.txt" if british else "lexicon-us-en.txt"
        with open(folder / name, encoding="utf-8") as handle:
            for line in handle:
                word, _, sounds = line.rstrip("\n").partition(" ")
                if word and sounds:
                    lexicon.setdefault(word, sounds.replace(" ", ""))
        tokens = {line.split(" ", 1)[0] for line in (folder / "tokens.txt").read_text(encoding="utf-8").splitlines()
                  if line and not line.startswith(" ")}
        return cls(lexicon, british, tokens | {" "})

    # --- sentences ---------------------------------------------------------------------

    def sentences(self, text: str) -> list[str]:
        """The text as pieces of phonemes, one sentence or less each."""
        sentences: list[str] = []
        current: list[str] = []
        word = ""

        def end_word() -> None:
            nonlocal word
            if word:
                said = self.word(word)
                if said:
                    current.append(said)
                word = ""

        def end_sentence() -> None:
            done = " ".join(current).strip()
            current.clear()
            if re.search(r"[^,.!?; ]", done):
                sentences.extend(_cut(done))

        for character in normalised(text, self.british):
            if character.isalpha() or (character == "'" and word):
                word += character
            elif character in ",.!?;:":
                end_word()
                mark = "," if character == ":" else character
                if current and current[-1][-1:] in ",.!?;":
                    if mark in ".!?":  # two marks in a row say nothing more
                        current[-1] = current[-1][:-1] + mark
                elif current:
                    current[-1] += mark
                if mark in ".!?;":
                    end_sentence()
            else:
                end_word()
        end_word()
        end_sentence()
        if self.tokens is None:
            return sentences
        kept = ("".join(c for c in sentence if c in self.tokens).strip() for sentence in sentences)
        return [sentence for sentence in kept if sentence]

    # --- words -----------------------------------------------------------------------

    def word(self, word: str) -> str:
        word = word.strip("'")
        if not word:
            return ""
        lower = word.lower()
        if lower in self.lexicon:
            return self.lexicon[lower]
        letters = [c for c in word if c.isalpha()]
        if len(letters) == 1 or (len(letters) <= 5 and word.isupper()):
            return self.spell(word)
        parts = capital_parts(word)
        if len(parts) > 1:
            return " ".join(self.word(part) for part in parts)
        return self.known(lower) or self.compound(lower) or self.rules(lower)

    def spell(self, letters: str) -> str:
        return " ".join(self.lexicon.get(letter.lower(), "") for letter in letters if letter.isalpha()).strip()

    def known(self, word: str) -> str | None:
        """The word, or a word of the list with a common ending."""
        if word in self.lexicon:
            return self.lexicon[word]
        for ending, sound in (("'s", None), ("s'", ""), ("'ll", "l"), ("'d", "d"), ("'ve", "v"), ("'re", "ɹ")):
            if word.endswith(ending) and word[:-len(ending)] in self.lexicon:
                base = self.lexicon[word[:-len(ending)]]
                return base + (_plural(base) if sound is None else sound)
        er = "ə" if self.british else "ɚ"
        endings = (("ing", lambda _: "ɪŋ"), ("ers", lambda _: er + "z"), ("er", lambda _: er), ("ly", lambda _: "li"),
                   ("ed", _past), ("d", _past), ("es", _plural), ("s", _plural))
        for ending, sound in endings:
            if not word.endswith(ending) or len(word) <= len(ending) + 2:
                continue
            stem = word[:-len(ending)]
            bases = [stem]
            if ending in ("ing", "ed", "er", "ers"):
                bases.append(stem + "e")  # making, made
                if len(stem) > 1 and stem[-1] == stem[-2]:
                    bases.append(stem[:-1])  # running
            if ending == "es" and stem.endswith("i"):
                bases.append(stem[:-1] + "y")  # cities
            for base in bases:
                if base in self.lexicon:
                    return self.lexicon[base] + sound(self.lexicon[base])
        return None

    def compound(self, word: str) -> str | None:
        """Two words of the list, each of three letters or more: github is git and hub."""
        if not 6 <= len(word) <= 24:
            return None
        for split in range(len(word) - 3, 2, -1):
            head, tail = word[:split], word[split:]
            if head in self.lexicon:
                rest = self.known(tail)
                if rest:
                    return self.lexicon[head] + rest
        return None

    def rules(self, word: str) -> str:
        """A word that is in no list, read by simple English letter rules."""
        return _rules(word, self.british)


def _plural(base: str) -> str:
    last = base[-1:]
    if last and last in "szʃʒʧʤ":
        return "ɪz"
    return "s" if last and last in "ptkfθ" else "z"


def _past(base: str) -> str:
    last = base[-1:]
    if last and last in "td":
        return "ɪd"
    return "t" if last and last in "pkfsʃʧθ" else "d"


def _cut(sentence: str, limit: int = _PIECE_LIMIT) -> list[str]:
    pieces = []
    while len(sentence) > limit:
        space = sentence.rfind(" ", 0, limit)
        space = space if space > 0 else limit
        pieces.append(sentence[:space])
        sentence = sentence[space:].lstrip()
    return pieces + ([sentence] if sentence else [])


_VOWELS = set("aeiouy")


def _rules(word: str, british: bool) -> str:
    letters = "".join(c for c in word.lower() if c.isalpha())
    if not letters:
        return ""
    gb = british
    # A final e after a consonant, a vowel and a consonant makes that vowel long and is not said: brine.
    long_at = -1
    if len(letters) >= 4 and letters[-1] == "e" and letters[-2] not in _VOWELS and letters[-3] in _VOWELS \
            and letters[-4] not in _VOWELS:
        long_at, letters = len(letters) - 3, letters[:-1]
    long = {"a": "A", "e": "iː" if gb else "i", "i": "I", "o": "Q" if gb else "O", "u": "juː" if gb else "ju", "y": "I"}
    short = {"a": "a" if gb else "æ", "e": "ɛ", "i": "ɪ", "o": "ɒ" if gb else "ɑ", "u": "ʌ", "y": "ɪ"}
    groups = (
        ("tion", "ʃən"), ("sion", "ʒən"), ("ture", "ʧə" if gb else "ʧɚ"), ("eigh", "A"), ("igh", "I"), ("tch", "ʧ"),
        ("dge", "ʤ"), ("sch", "sk"), ("ch", "ʧ"), ("sh", "ʃ"), ("th", "θ"), ("ph", "f"), ("wh", "w"), ("ck", "k"),
        ("ng", "ŋ"), ("qu", "kw"), ("ee", "iː" if gb else "i"), ("ea", "iː" if gb else "i"), ("oo", "uː" if gb else "u"),
        ("ou", "W"), ("ow", "Q" if gb else "O"), ("oa", "Q" if gb else "O"), ("ai", "A"), ("ay", "A"), ("ei", "A"),
        ("ey", "A"), ("au", "ɔː" if gb else "ɔ"), ("aw", "ɔː" if gb else "ɔ"), ("oi", "Y"), ("oy", "Y"),
        ("ue", "uː" if gb else "u"), ("ew", "juː" if gb else "ju"), ("ar", "ɑː" if gb else "ɑɹ"),
        ("or", "ɔː" if gb else "ɔɹ"), ("ir", "ɜː" if gb else "ɜɹ"), ("ur", "ɜː" if gb else "ɜɹ"),
    )
    consonants = {"b": "b", "d": "d", "f": "f", "h": "h", "j": "ʤ", "k": "k", "l": "l", "m": "m", "n": "n", "p": "p",
                  "q": "k", "r": "ɹ", "s": "s", "t": "t", "v": "v", "w": "w", "x": "ks", "z": "z"}
    out: list[str] = []
    stressed = False

    def add(sound: str) -> None:
        nonlocal stressed
        if not stressed and sound[:1] in _VOWEL_SOUNDS:
            out.append("ˈ")
            stressed = True
        out.append(sound)

    index = 1 if letters[:2] in ("kn", "wr", "gn") else 0
    while index < len(letters):
        letter, rest = letters[index], letters[index:]
        if index and letter == letters[index - 1] and letter not in _VOWELS:
            index += 1  # a double consonant is said once
            continue
        if rest.startswith("gh"):
            if index == 0:
                add("ɡ")
            index += 2
            continue
        if rest == "er":
            add("ə" if gb else "ɚ")
            break
        if index != long_at:
            group = next(((g, s) for g, s in groups if rest.startswith(g)), None)
            if group:
                add(group[1])
                index += len(group[0])
                continue
        following = letters[index + 1] if index + 1 < len(letters) else ""
        if letter in _VOWELS:
            if letter == "y" and index == 0:
                add("j")
            elif letter == "y" and index == len(letters) - 1:
                add("i")
            else:
                add(long[letter] if index == long_at else short[letter])
        elif letter == "c":
            add("s" if following in ("e", "i", "y") else "k")
        elif letter == "g":
            add("ʤ" if following in ("e", "i", "y") and index == len(letters) - 2 else "ɡ")
        else:
            add(consonants.get(letter, ""))
        index += 1
    return "".join(out)
