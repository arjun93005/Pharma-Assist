from conftest import ScriptedModel
from pharma_assist.extraction import AdverseEvent, Reaction, check_event, extract_adverse_event

TEXT = "A nurse reported that a 54-year-old man had severe nausea two days after Velortin."


def event(**changes):
    fields = {
        "product": "Velortin",
        "patient_age_years": 54,
        "patient_sex": "male",
        "reporter": "nurse",
        "onset": "two days after",
        "outcome": None,
        "serious": False,
        "reactions": [Reaction(term="Nausea", quote="severe nausea")],
    }
    return AdverseEvent(**{**fields, **changes})


async def test_complete_report():
    model = ScriptedModel(structured={"AdverseEvent": [event()]})
    result = await extract_adverse_event(model, TEXT)
    assert result.missing_elements == []
    assert result.unverified_reactions == []


def test_missing_parts_are_listed():
    result = check_event(event(reporter=None, patient_age_years=None, patient_sex=None), TEXT)
    assert result.missing_elements == ["patient", "reporter"]


def test_invented_quote_is_flagged():
    invented = Reaction(term="Rash", quote="developed a rash")
    assert check_event(event(reactions=[invented]), TEXT).unverified_reactions == ["Rash"]
