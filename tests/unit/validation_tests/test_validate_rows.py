import logging

import pytest
from pydantic import ValidationError

from my_project.scripts.validation import filter_valid_rows


def validation_error():
    return ValidationError.from_exception_data("Model", [])


@pytest.fixture
def model(mocker):
    return mocker.MagicMock()


def test_passes_each_row_to_the_model_in_order(model, mocker):
    sentinel, call = mocker.sentinel, mocker.call
    model.model_validate.side_effect = [sentinel.a, sentinel.b]

    result = filter_valid_rows([sentinel.row0, sentinel.row1], model)

    assert model.model_validate.call_args_list == [
        call(sentinel.row0),
        call(sentinel.row1),
    ]
    assert result == [sentinel.a, sentinel.b]


def test_empty_input(model):
    assert filter_valid_rows([], model) == []
    model.model_validate.assert_not_called()


def test_skips_failures_and_logs_their_indexes(model, mocker, caplog):
    sentinel = mocker.sentinel
    model.model_validate.side_effect = [
        validation_error(),
        sentinel.a,
        validation_error(),
    ]

    result = filter_valid_rows([{}, {}, {}], model)

    assert result == [sentinel.a]
    assert [r.getMessage() for r in caplog.records] == [
        "Invalid row: 0.",
        "Invalid row: 2.",
    ]
    for record in caplog.records:
        assert record.levelno == logging.ERROR
        assert record.exc_info[0] is ValidationError


def test_other_exceptions_propagate_and_stop_processing(model):
    model.model_validate.side_effect = [RuntimeError("boom"), None]

    with pytest.raises(RuntimeError, match="boom"):
        filter_valid_rows([{}, {}], model)

    assert model.model_validate.call_count == 1
