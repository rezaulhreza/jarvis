from jarvis.tui.complete import match_commands

COMMANDS = [("/compact", "Compact"), ("/context", "Context"), ("/model", "Model"), ("/mode", "Mode"),
            ("/copy", "Copy")]


def names(text):
    return [name for name, _ in match_commands(text, COMMANDS)]


def test_a_slash_lists_every_command_in_registry_order():
    assert names("/") == ["/compact", "/context", "/model", "/mode", "/copy"]


def test_typing_filters_by_prefix_and_ignores_case():
    assert names("/co") == ["/compact", "/context", "/copy"]
    assert names("/CoP") == ["/copy"]
    assert names("/zzz") == []


def test_the_exact_command_comes_first():
    assert names("/mode") == ["/mode", "/model"]


def test_no_list_after_the_name_or_for_ordinary_text():
    for text in ("", "hello", " /co", "/copy ", "/copy all", "/co\n"):
        assert names(text) == [], text


def test_a_name_that_appears_twice_is_listed_once():
    assert match_commands("/c", [("/copy", "built in"), ("/copy", "a workflow")]) == [("/copy", "built in")]
