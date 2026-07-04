from src.silver_labeling import convert_to_bio, resolve_overlaps


def test_overlap_resolution_prefers_symptom_over_keyword():
    resolved = resolve_overlaps([(0, 10, "KEYWORD"), (0, 10, "SYMPTOM")])
    assert resolved == [(0, 10, "SYMPTOM")]


def test_bio_conversion_handles_boundary_punctuation():
    result = convert_to_bio("Patient reports fever, cough.", [(16, 21, "SYMPTOM"), (23, 28, "SYMPTOM")])
    assert result == [
        ("Patient", "O"),
        ("reports", "O"),
        ("fever,", "B-SYMPTOM"),
        ("cough.", "B-SYMPTOM"),
    ]
