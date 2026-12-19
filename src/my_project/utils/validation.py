from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

config = ConfigDict(populate_by_name=True, extra="forbid", frozen=True)


class CorpusDoc(BaseModel):
    model_config = config

    id: str = Field(alias="_id", min_length=1)
    title: str
    text: str = Field(min_length=1)

    @field_validator("title", "text")
    @classmethod
    def strip(cls, v: str) -> str:
        return v.strip()


class Query(BaseModel):
    model_config = config

    id: str = Field(alias="_id", min_length=1)
    title: str | None
    text: str = Field(min_length=1)

    @field_validator("title", mode="before")
    @classmethod
    def empty_str_to_none(cls, v: str) -> str | None:
        if isinstance(v, str) and v.strip() == "":
            return None
        return v


class Qrel(BaseModel):
    model_config = config

    query_id: int = Field(alias="query-id", ge=0)
    corpus_id: int = Field(alias="corpus-id", ge=0)
    score: int = Field(ge=0)


def validate_rows(rows: list[dict], model: type[BaseModel]) -> list:
    valid_rows, errors = [], []

    for i, row in enumerate(rows):
        try:
            valid_rows.append(model.model_validate(row))
        except ValidationError as e:
            errors.append((i, e.errors(include_input=False)))
            # log here

    return valid_rows
