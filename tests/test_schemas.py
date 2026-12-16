import pytest
from pydantic import ValidationError

from schemas.document_models import SourceReference


def make_reference(**overrides):
    values = {
        "file_name": "datasheet.pdf",
        "document_id": "OIC-ME-DS-204",
        "revision": "A",
        "section": "2",
        "page": 1,
    }
    values.update(overrides)
    return SourceReference(**values)


@pytest.mark.parametrize("overrides, expected", [
    ({}, "OIC-ME-DS-204 Rev A §2, p.1"),
    ({"revision": None}, "OIC-ME-DS-204 §2, p.1"),
    ({"section": None}, "OIC-ME-DS-204 Rev A, p.1"),
    ({"page": None}, "OIC-ME-DS-204 Rev A §2"),
    ({"revision": None, "section": None, "page": None}, "OIC-ME-DS-204"),
])
def test_pdf_citation_formats(overrides, expected):
    assert make_reference(**overrides).citation == expected


def test_sheet_citation_with_row():
    reference = SourceReference(
        file_name="06_Technical_Query_Register.xlsx",
        document_id="06_Technical_Query_Register",
        sheet="TQ_Register",
        row=2,
    )

    assert reference.citation == "06_Technical_Query_Register / TQ_Register row 2"


def test_sheet_citation_without_row_omits_row():
    reference = SourceReference(
        file_name="06_Technical_Query_Register.xlsx",
        document_id="06_Technical_Query_Register",
        sheet="TQ_Register",
    )

    assert reference.citation == "06_Technical_Query_Register / TQ_Register"


def test_dumped_reference_revalidates_with_citation():
    reference = make_reference()

    assert SourceReference.model_validate(reference.model_dump()) == reference


def test_extra_fields_are_rejected():
    with pytest.raises(ValidationError):
        make_reference(unexpected="value")
