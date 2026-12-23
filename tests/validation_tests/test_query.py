import pytest
from pydantic_core._pydantic_core import ValidationError

from my_project.scripts.validation import Query


def test_Query_valid():
    query = Query(
        id=45,
        text="text",
        title="",
    )

    assert query.id == 45
    assert query.text == "text"
    assert query.title == ""


# Test id alias.
def test_Query_alias_round_trip():
    data = {
        "_id": 123,
        "title": "title",
        "text": "text",
    }

    query = Query.model_validate(data)

    assert query.id == 123
    assert query.model_dump(by_alias=True) == data


# Test required fields.
@pytest.mark.parametrize(
    "missing",
    [
        "_id",
        "title",
        "text",
    ],
)
def test_Query_missing_field(missing):
    data = {"_id": 1, "title": "title", "text": "text"}
    del data[missing]

    with pytest.raises(ValidationError) as exc_info:
        Query.model_validate(data)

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
def test_Query_valid_ids(id, expected_error):
    query = Query(
        id=id,
        title="title",
        text="text",
    )
    assert query.id == expected_error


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
def test_Query_invalid_ids(id, expected_error):
    with pytest.raises(ValidationError) as exc_info:
        Query(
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
def test_Query_invalid_text(text, expected_error):

    with pytest.raises(ValidationError) as exc_info:
        Query(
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
def test_Query_invalid_title(title, expected_error):

    with pytest.raises(ValidationError) as exc_info:
        Query(
            id=123,
            text="text",
            title=title,
        )

    assert exc_info.value.errors()[0]["type"] == expected_error
