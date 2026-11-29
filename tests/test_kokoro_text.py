"""Text to Kokoro phonemes, with a small word list in place of the model's."""

from jarvis.runtime.kokoro_text import Phonemes, capital_parts, normalised, number_words

LEXICON = {"run": "ɹˈʌn", "git": "ɡˈɪt", "hub": "hˈʌb", "open": "ˈQpᵊn", "code": "kˈQd", "hello": "həlˈQ",
           "there": "ðˈɛː", "a": "ˈA", "p": "pˈiː", "i": "ˈI", "make": "mˈAk", "city": "sˈɪti"}


def british() -> Phonemes:
    return Phonemes(LEXICON, british=True)


def test_numbers_money_times_and_symbols_become_words():
    assert number_words(105) == "one hundred and five" and number_words(105, british=False) == "one hundred five"
    assert number_words(1200) == "one thousand two hundred" and number_words(2026) == "two thousand and twenty-six"
    assert normalised("At 9:30, 9:05 or 10:00.") == "At nine thirty, nine oh five or ten o'clock."
    assert normalised("It costs £12.50, or $1.") == "It costs twelve pounds fifty pence, or one dollar."
    assert normalised("The 3rd and 21st, 45% of 1,200.") == \
        "The third and twenty-first, forty-five per cent of one thousand two hundred."
    assert normalised("pi is 3.14") == "pi is three point one four"
    assert normalised("see github.com & docs") == "see github dot com and docs"
    assert normalised("45%", british=False) == "forty-five percent"


def test_capital_parts():
    assert capital_parts("OpenCode") == ["Open", "Code"]
    assert capital_parts("JSONParser") == ["JSON", "Parser"]
    assert capital_parts("iPhone") == ["i", "Phone"]


def test_a_word_outside_the_list_still_has_a_sound():
    words = british()
    assert words.word("Hello") == "həlˈQ"
    assert words.word("runs") == "ɹˈʌnz" and words.word("running") == "ɹˈʌnɪŋ"  # an ending on a word of the list
    assert words.word("making") == "mˈAkɪŋ" and words.word("cities") == "sˈɪtiz"
    assert words.word("github") == "ɡˈɪthˈʌb"  # two words of the list
    assert words.word("OpenCode") == "ˈQpᵊn kˈQd"  # capital parts
    assert words.word("API") == "ˈA pˈiː ˈI"  # short and in capitals: spelt
    assert words.word("Jarvis") == "ʤˈɑːvɪs"  # letter rules
    assert Phonemes(LEXICON, british=False).word("Jarvis") == "ʤˈɑɹvɪs"


def test_sentences_keep_their_marks_and_split_at_the_end():
    words = british()
    assert words.sentences("Hello there. Hello, Jarvis!") == ["həlˈQ ðˈɛː.", "həlˈQ, ʤˈɑːvɪs!"]
    assert words.sentences("Hello?! ... ") == ["həlˈQ?"]
    assert words.sentences("```") == []


def test_symbols_the_model_does_not_know_are_left_out():
    words = Phonemes(LEXICON, tokens=set("həlˈQ. "))
    assert words.sentences("Hello there.") == ["həlˈQ ˈ."]  # ð, ɛ and ː of "there" are gone


def test_a_long_sentence_goes_in_pieces_cut_at_a_space():
    pieces = british().sentences(" ".join(["hello"] * 150) + ".")
    assert len(pieces) == 3 and all(len(piece) <= 400 for piece in pieces)
    assert all(not piece.startswith(" ") and not piece.endswith(" ") for piece in pieces)
