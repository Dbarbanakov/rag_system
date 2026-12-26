import pytest
from pydantic_core._pydantic_core import ValidationError

from my_project.scripts.validation import CorpusDoc


#  Successful validation.
def test_CorpusDoc_valid():
    doc = CorpusDoc(
        id=123,
        title="title",
        text="text",
    )

    assert doc.id == 123
    assert doc.title == "title"
    assert doc.text == "text"


# Test id alias.
def test_CorpusDoc_alias_round_trip():
    data = {
        "_id": 123,
        "title": "title",
        "text": "text",
    }

    doc = CorpusDoc.model_validate(data)

    assert doc.id == 123
    assert doc.model_dump(by_alias=True) == data


# Test required fields.
@pytest.mark.parametrize(
    "missing",
    [
        "_id",
        "title",
        "text",
    ],
)
def test_CorpusDoc_missing_field(missing):
    data = {"_id": 1, "title": "title", "text": "text"}
    del data[missing]

    with pytest.raises(ValidationError) as exc_info:
        CorpusDoc.model_validate(data)

    error = exc_info.value.errors()[0]
    assert error["type"] == "missing"
    assert error["loc"] == (missing,)


# Test id boundary and coercion.
@pytest.mark.parametrize(
    "id, expected_error",
    [
        (0, 0),
        ("0.0", 0),
        ("123", 123),
        (1.0, 1),
    ],
)
def test_CorpusDoc_valid_ids(id, expected_error):
    doc = CorpusDoc(id=id, title="title", text="text")
    assert doc.id == expected_error


@pytest.mark.parametrize(
    "id, expected_error",
    [
        (-1, "greater_than_equal"),
        ("-1", "greater_than_equal"),
        ([1], "int_type"),
        (None, "int_type"),
        ("Won't work!", "int_parsing"),
        ("", "int_parsing"),
        ("123!", "int_parsing"),
        ("1.5", "int_parsing"),
        (1.5, "int_from_float"),
    ],
)
def test_CorpusDoc_invalid_ids(id, expected_error):
    with pytest.raises(ValidationError) as exc_info:
        CorpusDoc(
            id=id,
            text="text",
            title="title",
        )

    assert exc_info.value.errors()[0]["type"] == expected_error


@pytest.mark.parametrize(
    "text, expected_error",
    [
        (1, "string_type"),
        (True, "string_type"),
        (["hello"], "string_type"),
        (None, "string_type"),
        ("", "string_too_short"),
        ("    ", "string_too_short"),
    ],
)
def test_CorpusDoc_invalid_text(text, expected_error):

    with pytest.raises(ValidationError) as exc_info:
        CorpusDoc(
            id=123,
            text=text,
            title="title",
        )

    assert exc_info.value.errors()[0]["type"] == expected_error


@pytest.mark.parametrize(
    "title, expected_error",
    [
        (1, "string_type"),
        (True, "string_type"),
        (["hello"], "string_type"),
        (None, "string_type"),
    ],
)
def test_CorpusDoc_invalid_title(title, expected_error):

    with pytest.raises(ValidationError) as exc_info:
        CorpusDoc(
            id=123,
            text="text",
            title=title,
        )

    assert exc_info.value.errors()[0]["type"] == expected_error
