from vigil.domain.models import Event, EventType
from vigil.services.summary import check, facts, parse, template

EVENTS = [
    Event(EventType.APPEARANCE, 3, 9, label="person", track_ids=[1], id=1),
    Event(EventType.ZONE, 4, 9, label="person", track_ids=[1], zone="hazard", id=2),
    Event(EventType.APPEARANCE, 12, 31, label="person", track_ids=[2], id=3),
    Event(EventType.FALL, 20, 25, label="person", track_ids=[2], verified=False, id=4),
]
KNOWN = {fact.id: fact for fact in facts(75.0, EVENTS, 2)}


def test_facts_list_stats_and_every_event():
    assert list(KNOWN) == ["S0", "E1", "E2", "E3", "E4"]
    assert "01:15" in KNOWN["S0"].text and "2 person" in KNOWN["S0"].text


def test_supported_sentence_passes():
    text = "A person entered zone 'hazard' at 00:04 and stayed until 00:09."
    assert check(text, ["E2"], KNOWN) == []
    assert check("Two people were seen in the video.", ["E1", "E3"], KNOWN) == []


def test_wrong_time_number_and_missing_citation_are_caught():
    assert check("A person entered the zone at 00:15.", ["E2"], KNOWN) == [
        "time 00:15 is not in the cited facts"
    ]
    assert check("Three people were seen.", ["E1", "E3"], KNOWN) == [
        "number 3 is not in the cited facts"
    ]
    assert check("A person was seen.", [], KNOWN) == ["cites no facts"]
    assert check("A person was seen.", ["E9"], KNOWN) == ["cites unknown facts ['E9']"]


def test_event_types_objects_and_zones_must_be_cited():
    assert "mentions a fall without citing one" in check("A person fell.", ["E1"], KNOWN)
    assert "mentions a crowd without citing one" in check("A crowd formed.", ["E1"], KNOWN)
    assert "car is not in the cited facts" in check("A car arrived.", ["E1"], KNOWN)
    assert "zone 'hazard' is not in the cited facts" in check(
        "A person was in 'hazard'.", ["E1"], KNOWN
    )


def test_negations_and_confirmation():
    assert "says there was no fall, but a fall was detected" in check(
        "There were no falls.", ["S0"], KNOWN
    )
    assert check("No crowd formed.", ["S0"], KNOWN) == []
    assert "calls an unconfirmed fall confirmed" in check(
        "A confirmed fall happened at 00:20.", ["E4"], KNOWN
    )


def test_template_states_only_counted_facts():
    text = template(list(KNOWN.values()), EVENTS, 75.0)
    assert text.startswith("The video is 01:15 long. Objects seen: 2 person.")
    assert "Zone visits: 1 in 'hazard'." in text and "falls at 00:20" in text


def test_fall_timing_details_are_not_countable_numbers():
    fall = Event(EventType.FALL, 2.0, 3.2, label="person", track_ids=[1], id=1)
    fall.details = {"confirm_t": 3.2, "lying_t": 2.2, "drop": 0.5}
    known = {fact.id: fact for fact in facts(10.0, [fall], 1)}
    assert "number 3 is not in the cited facts" in check("3 people fell.", ["E1"], known)


def test_negation_after_the_word_and_stats_backed_mentions():
    no_falls = {fact.id: fact for fact in facts(10.0, EVENTS[:2], 1)}
    assert check("The video lasts 00:10 and falls were not detected.", ["S0"], no_falls) == []
    assert check("Falls were detected.", ["S0"], KNOWN) == []


def test_parse_keeps_complete_sentences_of_a_cut_off_answer():
    answer = (
        '{"sentences": [{"text": "A person entered at 00:04.", "facts": ["E2"]},'
        ' {"text": "Then a person fell at 00:2'
    )
    assert parse(answer) == [{"text": "A person entered at 00:04.", "facts": ["E2"]}]


def test_durations_are_checked_with_their_units():
    assert check("A person is visible for 6 seconds.", ["E1"], KNOWN) == []
    assert check("The video lasts 75 seconds.", ["S0"], KNOWN) == []
    assert check("A person is visible for 6 minutes.", ["E1"], KNOWN) == [
        "duration 6 minutes is not in the cited facts"
    ]
