from laccei_classifier.language import decide, detect_lingua


def test_decide_agree():
    assert decide("en", 0.99, "en", 0.97) == ("en", "agree")


def test_decide_low_confidence():
    assert decide("en", 0.99, "en", 0.60) == ("en", "agree_low_confidence")


def test_decide_disagree_flags():
    assert decide("es", 0.95, "en", 0.70) == ("es", "disagree")


def test_lingua_on_laccei_languages():
    out = detect_lingua([
        "This study evaluates a rooftop photovoltaic system at a rural hospital.",
        "Este estudio evalúa un sistema fotovoltaico en un hospital rural.",
        "Este estudo avalia um sistema fotovoltaico em um hospital rural.",
    ])
    assert [o[0] for o in out] == ["en", "es", "pt"]
