import pytest
from pydantic import ValidationError

from my_project.scripts.validation import CorpusDoc, Qrel, Query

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

MODEL_CASES = {
    CorpusDoc: {"_id": 123, "title": "title", "text": "text"},
    Query: {"_id": 123, "title": "title", "text": "text"},
    Qrel: {"query-id": 42, "corpus-id": 128, "score": 1},
}

MISSING_FIELD_CASES = [
    (model_cls, field) for model_cls, data in MODEL_CASES.items() for field in data
]


def assert_single_error(model_cls, data, error_type, field):
    with pytest.raises(ValidationError) as exc_info:
        model_cls.model_validate(data)

    errors = exc_info.value.errors()
    assert len(errors) == 1
    assert errors[0]["type"] == error_type
    assert errors[0]["loc"] == (field,)


@pytest.fixture(params=MODEL_CASES, ids=lambda m: m.__name__)
def model_case(request):
    return request.param, dict(MODEL_CASES[request.param])


class TestModelConfig:
    def test_extra_field_forbidden(self, model_case):
        model_cls, data = model_case
        data["extra"] = "value"

        assert_single_error(model_cls, data, "extra_forbidden", "extra")

    def test_populate_by_name(self, model_case):
        model_cls, data = model_case
        model = model_cls.model_validate(data)

        # model_dump() uses field names (id, query_id), not aliases
        assert model_cls.model_validate(model.model_dump()) == model

    @pytest.mark.parametrize("model_cls", [CorpusDoc, Query])
    @pytest.mark.parametrize("field", ["title", "text"])
    def test_strips_whitespace(self, model_cls, field):
        data = {**MODEL_CASES[model_cls], field: "  hello world \n"}

        model = model_cls.model_validate(data)

        assert getattr(model, field) == "hello world"


class TestAllModels:
    @pytest.mark.parametrize("model_cls, data", MODEL_CASES.items())
    def test_valid(self, model_cls, data):
        model = model_cls.model_validate(data)

        assert model.model_dump(by_alias=True) == data

    @pytest.mark.parametrize("model_cls, missing", MISSING_FIELD_CASES)
    def test_missing_field(self, model_cls, missing):
        data = {k: v for k, v in MODEL_CASES[model_cls].items() if k != missing}

        assert_single_error(model_cls, data, "missing", missing)


@pytest.mark.parametrize("model_cls", [CorpusDoc, Query])
class TestCorpusDocAndQuery:
    @pytest.mark.parametrize("raw_id, expected_id", VALID_IDS)
    def test_valid_ids(self, model_cls, raw_id, expected_id):
        data = {**MODEL_CASES[model_cls], "_id": raw_id}

        assert model_cls.model_validate(data).id == expected_id

    @pytest.mark.parametrize("raw_id, error_type", INVALID_INT_ERRORS)
    def test_invalid_ids(self, model_cls, raw_id, error_type):
        data = {**MODEL_CASES[model_cls], "_id": raw_id}

        assert_single_error(model_cls, data, error_type, "_id")

    @pytest.mark.parametrize("field", ["title", "text"])
    @pytest.mark.parametrize("value", [1, True, ["hello"], None])
    def test_wrong_string_type(self, model_cls, field, value):
        data = {**MODEL_CASES[model_cls], field: value}

        assert_single_error(model_cls, data, "string_type", field)

    @pytest.mark.parametrize("value", ["", "    "])
    def test_empty_text(self, model_cls, value):
        data = {**MODEL_CASES[model_cls], "text": value}

        assert_single_error(model_cls, data, "string_too_short", "text")

    def test_empty_title_allowed(self, model_cls):
        data = {**MODEL_CASES[model_cls], "title": ""}

        assert model_cls.model_validate(data).title == ""


class TestQrel:
    @pytest.mark.parametrize("field", ["query-id", "corpus-id"])
    @pytest.mark.parametrize("raw_id, expected_id", VALID_IDS)
    def test_valid_ids(self, field, raw_id, expected_id):
        data = {**MODEL_CASES[Qrel], field: raw_id}

        qrel = Qrel.model_validate(data)

        assert qrel.model_dump(by_alias=True)[field] == expected_id

    @pytest.mark.parametrize("field", ["query-id", "corpus-id"])
    @pytest.mark.parametrize("raw_id, error_type", INVALID_INT_ERRORS)
    def test_invalid_ids(self, field, raw_id, error_type):
        data = {**MODEL_CASES[Qrel], field: raw_id}

        assert_single_error(Qrel, data, error_type, field)

    def test_alias_mapping(self):
        qrel = Qrel.model_validate(MODEL_CASES[Qrel])

        assert (qrel.query_id, qrel.corpus_id) == (42, 128)

    @pytest.mark.parametrize(
        "raw_score, expected_score",
        [(0, 0), ("0", 0), (1, 1), ("1", 1), (1.0, 1)],
    )
    def test_valid_score(self, raw_score, expected_score):
        data = {**MODEL_CASES[Qrel], "score": raw_score}

        assert Qrel.model_validate(data).score == expected_score

    @pytest.mark.parametrize(
        "raw_score, error_type",
        [*INVALID_INT_ERRORS, (2, "less_than"), ("2", "less_than")],
    )
    def test_invalid_score(self, raw_score, error_type):
        data = {**MODEL_CASES[Qrel], "score": raw_score}

        assert_single_error(Qrel, data, error_type, "score")
