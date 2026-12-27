from vigil.domain.mentions import mentions


def test_synonyms_plurals_and_phrases():
    text = "Two workers walk past a parked sedan and a fire hydrant near three bikes."
    assert mentions(text) == {"person", "car", "fire hydrant", "bicycle"}


def test_longest_phrase_wins():
    assert mentions("A teddy bear sits on a bed.") == {"teddy bear", "bed"}
    assert mentions("A man holds a baseball bat.") == {"person", "baseball bat"}


def test_negated_clauses_are_skipped():
    assert mentions("There are no people or vehicles visible.") == set()
    assert mentions("A white car drives, but there are no people.") == {"car"}
    assert mentions("An empty room without any chairs.") == set()


def test_colour_words_are_not_objects():
    assert mentions("A worker in an orange vest.") == {"person"}


def test_compounds_and_modifiers_are_not_objects():
    assert mentions("A toilet with a cow-patterned lid.") == {"toilet"}
    assert mentions("The legs of an adult bird.") == {"bird"}
