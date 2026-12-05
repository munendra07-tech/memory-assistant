import pytest

from app.extract import Fact, LLMFactExtractor, RuleFactExtractor, extractor_from_name
from app.llm import EchoLLM


@pytest.mark.parametrize(
    "message, expected",
    [
        ("I live in Pune.", ["User lives in Pune"]),
        ("My name is Asha", ["User's name is Asha"]),
        ("I love spicy food!", ["User loves spicy food"]),
        ("I work as a data engineer.", ["User works as a data engineer"]),
        ("I don't eat mushrooms.", ["User does not eat mushrooms"]),
        ("I live in Delhi. I enjoy cricket.", ["User lives in Delhi", "User enjoys cricket"]),
    ],
)
def test_rule_extractor_rewrites_first_person_facts(message, expected):
    assert [f.text for f in RuleFactExtractor().extract(message)] == expected


def test_rule_extractor_ignores_questions_and_chatter():
    assert RuleFactExtractor().extract("Where do I live?") == []
    assert RuleFactExtractor().extract("Hello there, how are you today") == []


class _FakeLLM:
    def __init__(self, reply):
        self.reply = reply

    def complete(self, system, user):
        return self.reply


def test_llm_extractor_parses_a_json_array_even_with_surrounding_text():
    llm = _FakeLLM('Sure! ["User lives in Pune", "  ", 5, "User likes tea"] Hope that helps.')
    assert LLMFactExtractor(llm).extract("anything") == [Fact("User lives in Pune"), Fact("User likes tea")]


@pytest.mark.parametrize("reply", ["no json here", "[not valid json", ""])
def test_llm_extractor_returns_empty_on_unparseable_output(reply):
    assert LLMFactExtractor(_FakeLLM(reply)).extract("anything") == []


@pytest.mark.parametrize(
    "message, key",
    [
        ("I live in Pune.", "lives_in"),
        ("My name is Asha.", "name"),
        ("I work as a nurse.", "works_as"),
        ("I work at a bank.", "works_at"),
        ("My favourite colour is green.", "attr:favourite_colour"),
    ],
)
def test_single_valued_facts_get_a_key(message, key):
    assert RuleFactExtractor().extract(message)[0].key == key


@pytest.mark.parametrize("message", ["I love tea.", "I have a dog.", "I am vegetarian.", "I don't eat mushrooms."])
def test_multi_valued_facts_get_no_key(message):
    assert RuleFactExtractor().extract(message)[0].key is None


# ---- the language-model extractor assigns keys, but only from a fixed list ----

def test_llm_extractor_accepts_objects_with_keys():
    llm = _FakeLLM('[{"text": "User lives in Pune", "key": "lives_in"}, {"text": "User loves tea", "key": null}]')
    assert LLMFactExtractor(llm).extract("x") == [Fact("User lives in Pune", "lives_in"), Fact("User loves tea", None)]


@pytest.mark.parametrize("key", ["name", "lives_in", "works_as", "works_at", "attr:favourite_colour"])
def test_allowed_keys_are_kept(key):
    llm = _FakeLLM(json_for("User fact", key))
    assert LLMFactExtractor(llm).extract("x") == [Fact("User fact", key)]


@pytest.mark.parametrize("key", ["", "Lives_In", "attr:", "attr:Has Space", "attr:" + "a" * 41, "anything_else", 5, ["name"]])
def test_invented_or_malformed_keys_are_dropped_not_trusted(key):
    llm = _FakeLLM(json_for("User fact", key))
    assert LLMFactExtractor(llm).extract("x") == [Fact("User fact", None)]


def test_llm_extractor_skips_items_it_cannot_use():
    llm = _FakeLLM('[{"text": 5}, {"key": "name"}, {"text": "   "}, null, {"text": "User likes tea"}]')
    assert LLMFactExtractor(llm).extract("x") == [Fact("User likes tea", None)]


def json_for(text, key):
    import json
    return json.dumps([{"text": text, "key": key}])


def test_extractor_from_name():
    assert isinstance(extractor_from_name("rules"), RuleFactExtractor)
    assert isinstance(extractor_from_name("llm", _FakeLLM("[]")), LLMFactExtractor)
    with pytest.raises(RuntimeError):
        extractor_from_name("llm", EchoLLM())  # offline echo cannot extract facts
    with pytest.raises(RuntimeError):
        extractor_from_name("llm", None)
    with pytest.raises(ValueError):
        extractor_from_name("nope")


# ---- everyday phrasings (each of these was missed or garbled before) ----

@pytest.mark.parametrize(
    "message, expected",
    [
        # Joined sentences are split, so each fact is stored on its own and keeps its key.
        ("I like tea and I live in Pune.", [("User likes tea", None), ("User lives in Pune", "lives_in")]),
        ("I live in Pune and work as a teacher.",
         [("User lives in Pune", "lives_in"), ("User works as a teacher", "works_as")]),
        ("I love hiking, and I hate rain.", [("User loves hiking", None), ("User hates rain", None)]),
        ("I like tea but I don't drink coffee.", [("User likes tea", None), ("User does not drink coffee", None)]),
        # Moves replace where the user lives.
        ("I moved to Delhi.", [("User lives in Delhi", "lives_in")]),
        ("I just moved to Delhi.", [("User lives in Delhi", "lives_in")]),
        ("I have moved to Delhi.", [("User lives in Delhi", "lives_in")]),
        ("I've moved to Delhi.", [("User lives in Delhi", "lives_in")]),
        ("I'm living in Bangalore now.", [("User lives in Bangalore", "lives_in")]),
        ("I am based in Mumbai.", [("User lives in Mumbai", "lives_in")]),
        ("I live in Pune now.", [("User lives in Pune", "lives_in")]),
        ("Now I am based in Delhi.", [("User lives in Delhi", "lives_in")]),
        # Job changes replace the job or employer.
        ("I'm working as a nurse.", [("User works as a nurse", "works_as")]),
        ("I now work at TCS.", [("User works at TCS", "works_at")]),
        ("I started working at Infosys.", [("User works at Infosys", "works_at")]),
        ("I'm working for Wipro.", [("User works for Wipro", "works_at")]),
        # Names.
        ("Call me Ravi.", [("User's name is Ravi", "name")]),
        ("I'm called Ravi.", [("User's name is Ravi", "name")]),
        # Smaller ones.
        ("I've got two cats.", [("User has two cats", None)]),
        ("I can't eat eggs.", [("User does not eat eggs", None)]),
        ("I cannot drink milk.", [("User does not drink milk", None)]),
        ("I speak Telugu and Hindi.", [("User speaks Telugu and Hindi", None)]),
        ("I study at IIT Madras.", [("User studies at IIT Madras", None)]),
        ("I'm studying computer science.", [("User studies computer science", None)]),
    ],
)
def test_everyday_phrasings(message, expected):
    assert [(f.text, f.key) for f in RuleFactExtractor().extract(message)] == expected


@pytest.mark.parametrize(
    "message, expected",
    [
        # "and" inside one fact is not a split point: no "I" or known verb follows it.
        ("I speak Telugu and Hindi.", ["User speaks Telugu and Hindi"]),
        ("I like bread and butter.", ["User likes bread and butter"]),
        ("My parents are Ravi and Asha.", ["User's parents are Ravi and Asha"]),
    ],
)
def test_and_inside_one_fact_is_kept(message, expected):
    assert [f.text for f in RuleFactExtractor().extract(message)] == expected


def test_attribute_keys_are_letters_digits_and_underscores_only():
    [fact] = RuleFactExtractor().extract("My wife's name is Asha.")
    assert fact.text == "User's wife's name is Asha"
    assert fact.key == "attr:wifes_name"


@pytest.mark.parametrize("message", ["I'm a teacher.", "I'm a vegetarian."])
def test_i_am_a_is_not_guessed_to_be_a_job(message):
    # "I'm a teacher" and "I'm a vegetarian" look the same to a rule; replacing a job by mistake is worse than missing it.
    assert RuleFactExtractor().extract(message)[0].key is None


def test_a_move_replaces_the_old_city_in_the_store():
    from qdrant_client import QdrantClient

    from app.embeddings import embedder_from_name
    from app.memory import MemoryStore

    store = MemoryStore(embedder_from_name("hash"), client=QdrantClient(":memory:"))
    extractor = RuleFactExtractor()
    for message in ["I live in Pune.", "I just moved to Delhi."]:
        for fact in extractor.extract(message):
            store.add("u1", fact.text, key=fact.key)
    assert [m.text for m in store.list("u1")] == ["User lives in Delhi"]


def test_live_and_work_split_only_as_a_place_or_a_job():
    assert [f.text for f in RuleFactExtractor().extract("I like rock and live music.")] == ["User likes rock and live music"]
    assert [f.text for f in RuleFactExtractor().extract("I work at Infosys and live in Pune.")] == [
        "User works at Infosys",
        "User lives in Pune",
    ]
