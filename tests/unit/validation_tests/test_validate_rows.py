import logging

import pytest
from pydantic import BaseModel, ValidationError

from my_project.scripts.validation import filter_valid_rows


class Row(BaseModel):
    value: int


def test_keeps_valid_rows_in_order_and_logs_invalid_indexes(caplog):
    rows = [{"value": "bad"}, {"value": 1}, {}, {"value": 2}]

    result = filter_valid_rows(rows, Row)

    assert result == [Row(value=1), Row(value=2)]
    assert [r.getMessage() for r in caplog.records] == [
        "Invalid row: 0.",
        "Invalid row: 2.",
    ]
    for record in caplog.records:
        assert record.levelno == logging.ERROR
        assert record.exc_info[0] is ValidationError


def test_empty_input():
    assert filter_valid_rows([], Row) == []


def test_other_exceptions_propagate_and_stop_processing(model):
    model.model_validate.side_effect = [RuntimeError("boom"), None]

    with pytest.raises(RuntimeError, match="boom"):
        filter_valid_rows([{}, {}], model)

    assert model.model_validate.call_count == 1
