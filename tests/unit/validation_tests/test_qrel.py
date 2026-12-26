import pytest
from pydantic_core._pydantic_core import ValidationError

from my_project.scripts.validation import Qrel


def test_Qrel_valid():
    qrel = Qrel(
        query_id=12,
        corpus_id=7451,
        score=1,
    )

    assert qrel.query_id == 12
    assert qrel.corpus_id == 7451
    assert qrel.score == 1


# Test  aliases.
def test_Qrel_alias_round_trip():
    data = {
        "query-id": 1,
        "corpus-id": 2,
        "score": 1,
    }

    qrel = Qrel.model_validate(data)

    assert qrel.query_id == 1
    assert qrel.corpus_id == 2
    assert qrel.model_dump(by_alias=True) == data


# Test required fields.
@pytest.mark.parametrize(
    "missing",
    [
        "query-id",
        "corpus-id",
        "score",
    ],
)
def test_Query_missing_field(missing):
    data = {"query-id": 1, "corpus-id": 2, "score": 1}
    del data[missing]

    with pytest.raises(ValidationError) as exc_info:
        Qrel.model_validate(data)

    error = exc_info.value.errors()[0]
    assert error["type"] == "missing"
    assert error["loc"] == (missing,)


# Test query_id boundary and coercion.
@pytest.mark.parametrize(
    "id, expected_error",
    [
        (0, 0),
        ("0.0", 0),
        ("123", 123),
        (1.0, 1),
    ],
)
def test_Qrel_valid_query_ids(id, expected_error):
    qrel = Qrel(
        query_id=id,
        corpus_id=2,
        score=1,
    )
    assert qrel.query_id == expected_error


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
def test_Qrel_invalid_query_ids(id, expected_error):
    with pytest.raises(ValidationError) as exc_info:
        Qrel(
            query_id=id,
            corpus_id=2,
            score=1,
        )

    assert exc_info.value.errors()[0]["type"] == expected_error


# Test corpus_id boundary and coercion.
@pytest.mark.parametrize(
    "id, expected_error",
    [
        (0, 0),
        ("0.0", 0),
        ("123", 123),
        (1.0, 1),
    ],
)
def test_Qrel_valid_corpus_ids(id, expected_error):
    qrel = Qrel(
        query_id=1,
        corpus_id=id,
        score=1,
    )
    assert qrel.corpus_id == expected_error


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
def test_Qrel_invalid_corpus_ids(id, expected_error):
    with pytest.raises(ValidationError) as exc_info:
        Qrel(
            query_id=1,
            corpus_id=id,
            score=1,
        )

    assert exc_info.value.errors()[0]["type"] == expected_error


# Test query_id boundary and coercion.
@pytest.mark.parametrize(
    "score, expected_error",
    [
        (0, 0),
        ("0.0", 0),
        ("1", 1),
        (1.0, 1),
    ],
)
def test_Qrel_valid_scores(score, expected_error):
    qrel = Qrel(
        query_id=1,
        corpus_id=2,
        score=score,
    )
    assert qrel.score == expected_error


@pytest.mark.parametrize(
    "score, expected_error",
    [
        (-1, "greater_than_equal"),
        ("-1", "greater_than_equal"),
        (2, "less_than"),
        ("2", "less_than"),
        ([1], "int_type"),
        (None, "int_type"),
        ("Won't work!", "int_parsing"),
        ("", "int_parsing"),
        ("123!", "int_parsing"),
        ("1.5", "int_parsing"),
        (1.5, "int_from_float"),
    ],
)
def test_Qrel_invalid_scores(score, expected_error):
    with pytest.raises(ValidationError) as exc_info:
        Qrel(
            query_id=1,
            corpus_id=2,
            score=score,
        )

    assert exc_info.value.errors()[0]["type"] == expected_error
