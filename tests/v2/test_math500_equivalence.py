from v2.math500_equivalence import canonical_math500_answer, math500_answers_equal


def test_positive_equivalences():
    pairs = [
        (r"\frac{1}{2}", r"\dfrac12"),
        (r"\left(3,\frac{\pi}{2}\right)", r"( 3, \dfrac{\pi}{2} )"),
        (r"\text{Evelyn}", "Evelyn"),
        (r"90^\circ", r"90^{\circ}"),
        ("90", r"90^{\circ}"),
        ("42", r"42\text{ inches}"),
        (r"10,\!080", "10080"),
        ("0.5", r"\frac{1}{2}"),
        ("2/4", r"\frac{1}{2}"),
        ("p - q", "p-q"),
    ]
    for a, b in pairs:
        assert math500_answers_equal(a, b), (a, b, canonical_math500_answer(a), canonical_math500_answer(b))


def test_negative_equivalences():
    for a, b in [("1", "2"), (r"\frac12", r"\frac23"), ("p-q", "p+q"), ("Evelyn", "Carla")]:
        assert not math500_answers_equal(a, b), (a, b)
