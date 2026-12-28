import pytest
from pydantic import ValidationError

from my_project.scripts.validation import CorpusDoc, Qrel, Query

MODEL_FIXTURES = [
    (CorpusDoc, "valid_data"),
    (Query, "valid_data"),
    (Qrel, "valid_data_qrel"),
]

TEXT_FIELDS = {"id": "_id", "title": "title", "text": "text"}
QREL_FIELDS = {"query_id": "query-id", "corpus_id": "corpus-id", "score": "score"}

MODEL_FIELDS = {
    CorpusDoc: TEXT_FIELDS,
    Query: TEXT_FIELDS,
    Qrel: QREL_FIELDS,
}

VALID_IDS = [
    (0, 0),
    ("0.0", 0),
    ("123", 123),
    (1.0, 1),
]

INVALID_INT_ERRORS = [
    (-1, "greater_than_equal"),
    (1.5, "int_from_float"),
    ("abc", "int_parsing"),
    (None, "int_type"),
]


def assert_single_error(model_cls, data, error_type, field):
    with pytest.raises(ValidationError) as exc_info:
        model_cls.model_validate(data)

    errors = exc_info.value.errors()
    assert len(errors) == 1
    assert errors[0]["type"] == error_type
    assert errors[0]["loc"] == (field,)


@pytest.fixture
def valid_data():
    return {"_id": 123, "title": "title", "text": "text"}


@pytest.fixture
def valid_data_qrel():
    return {"query-id": 42, "corpus-id": 128, "score": 1}


# ---- Model config: ----
# populate_by_name, str_strip_whitespace, extra="forbid"
@pytest.mark.parametrize("model_cls, fixture_name", MODEL_FIXTURES)
def test_model_extra_field_forbidden(model_cls, fixture_name, request):
    data = request.getfixturevalue(fixture_name)
    data["extra"] = "value"

    assert_single_error(model_cls, data, "extra_forbidden", "extra")


@pytest.mark.parametrize("model_cls, fixture_name", MODEL_FIXTURES)
def test_model_populate_by_name(model_cls, fixture_name, request):
    data = request.getfixturevalue(fixture_name)

    model = model_cls.model_validate(data)

    # model.model_dump() returns field names (id, query_id, corpus_id),
    # so validating that output fails if populate_by_name=True is removed.
    assert model_cls.model_validate(model.model_dump()) == model


@pytest.mark.parametrize("model_cls", [CorpusDoc, Query])
@pytest.mark.parametrize("field", ["title", "text"])
def test_model_strips_whitespace(model_cls, valid_data, field):
    valid_data[field] = "  hello world \n"

    model = model_cls.model_validate(valid_data)

    assert getattr(model, field) == "hello world"


# ---- Valid input, aliases and missing fields: all models ----
@pytest.mark.parametrize("model_cls, fixture_name", MODEL_FIXTURES)
def test_model_valid(model_cls, fixture_name, request):
    data = request.getfixturevalue(fixture_name)

    model = model_cls.model_validate(data)

    for attr, key in MODEL_FIELDS[model_cls].items():
        assert getattr(model, attr) == data[key]


@pytest.mark.parametrize("model_cls, fixture_name", MODEL_FIXTURES)
def test_model_alias_round_trip(model_cls, fixture_name, request):
    data = request.getfixturevalue(fixture_name)

    model = model_cls.model_validate(data)

    assert model.model_dump(by_alias=True) == data


@pytest.mark.parametrize(
    "model_cls, fixture_name, missing",
    [
        (CorpusDoc, "valid_data", "_id"),
        (CorpusDoc, "valid_data", "title"),
        (CorpusDoc, "valid_data", "text"),
        (Query, "valid_data", "_id"),
        (Query, "valid_data", "title"),
        (Query, "valid_data", "text"),
        (Qrel, "valid_data_qrel", "query-id"),
        (Qrel, "valid_data_qrel", "corpus-id"),
        (Qrel, "valid_data_qrel", "score"),
    ],
)
def test_model_missing_field(model_cls, fixture_name, missing, request):
    data = request.getfixturevalue(fixture_name)
    del data[missing]

    assert_single_error(model_cls, data, "missing", missing)


# ---- CorpusDoc and Query: ids, title, text ----
@pytest.mark.parametrize("model_cls", [CorpusDoc, Query])
@pytest.mark.parametrize("raw_id, expected_id", VALID_IDS)
def test_model_valid_ids(model_cls, valid_data, raw_id, expected_id):
    valid_data["_id"] = raw_id

    model = model_cls.model_validate(valid_data)

    assert model.id == expected_id


@pytest.mark.parametrize("model_cls", [CorpusDoc, Query])
@pytest.mark.parametrize("raw_id, error_type", INVALID_INT_ERRORS)
def test_model_invalid_ids(model_cls, valid_data, raw_id, error_type):
    valid_data["_id"] = raw_id
    assert_single_error(model_cls, valid_data, error_type, "_id")


@pytest.mark.parametrize("model_cls", [CorpusDoc, Query])
@pytest.mark.parametrize("field", ["title", "text"])
@pytest.mark.parametrize("value", [1, True, ["hello"], None])
def test_model_wrong_string_type(model_cls, valid_data, field, value):
    valid_data[field] = value
    assert_single_error(model_cls, valid_data, "string_type", field)


@pytest.mark.parametrize("model_cls", [CorpusDoc, Query])
@pytest.mark.parametrize("value", ["", "    "])
def test_model_empty_text(model_cls, valid_data, value):
    valid_data["text"] = value
    assert_single_error(model_cls, valid_data, "string_too_short", "text")


@pytest.mark.parametrize("model_cls", [CorpusDoc, Query])
def test_model_empty_title_allowed(model_cls, valid_data):
    valid_data["title"] = ""

    assert model_cls.model_validate(valid_data).title == ""


# ---- Qrel: ids and score ----
@pytest.mark.parametrize("field", ["query-id", "corpus-id"])
@pytest.mark.parametrize("raw_id, expected_id", VALID_IDS)
def test_Qrel_valid_ids(valid_data_qrel, field, raw_id, expected_id):
    valid_data_qrel[field] = raw_id

    qrel = Qrel.model_validate(valid_data_qrel)

    assert qrel.model_dump(by_alias=True)[field] == expected_id


@pytest.mark.parametrize("field", ["query-id", "corpus-id"])
@pytest.mark.parametrize("raw_id, error_type", INVALID_INT_ERRORS)
def test_Qrel_invalid_ids(valid_data_qrel, field, raw_id, error_type):
    valid_data_qrel[field] = raw_id
    assert_single_error(Qrel, valid_data_qrel, error_type, field)


@pytest.mark.parametrize(
    "raw_score, expected_score",
    [
        (0, 0),
        (1, 1),
        ("0", 0),
        ("1", 1),
        (1.0, 1),
    ],
)
def test_Qrel_valid_score(valid_data_qrel, raw_score, expected_score):
    valid_data_qrel["score"] = raw_score

    qrel = Qrel.model_validate(valid_data_qrel)

    assert qrel.score == expected_score


@pytest.mark.parametrize(
    "raw_score, error_type",
    [
        *INVALID_INT_ERRORS,
        (2, "less_than"),
        ("2", "less_than"),
    ],
)
def test_Qrel_invalid_score(valid_data_qrel, raw_score, error_type):
    valid_data_qrel["score"] = raw_score
    assert_single_error(Qrel, valid_data_qrel, error_type, "score")
