import pytest
from pydantic_core._pydantic_core import ValidationError

from my_project.scripts.validation import CorpusDoc, Qrel, Query


#  Successful validation.
def test_CorpusDoc_valid():
    doc = CorpusDoc(
        id=123,
        text="title",
        title="text",
    )

    assert doc.id == 123
    assert doc.text == "title"
    assert doc.title == "text"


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


# Test id boundary and coercion.
@pytest.mark.parametrize(
    "raw_id, expected",
    [
        (0, 0),
        ("123", 123),
        (1.0, 1),
    ],
)
def test_CorpusDoc_accepted_ids(raw_id, expected):
    doc = CorpusDoc(id=raw_id, title="title", text="text")
    assert doc.id == expected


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
def test_CorpusDoc_invalid_id(id, expected_error):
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


def test_valid_Query():
    query = Query(
        id=45,
        text="text",
        title="",
    )

    assert query.id == 45
    assert query.text == "text"
    assert query.title == ""


def test_valid_Qrel():
    qrel = Qrel(
        query_id=12,
        corpus_id=7451,
        score=1,
    )

    assert qrel.query_id == 12
    assert qrel.corpus_id == 7451
    assert qrel.score == 1
