"""
Define the document and tool-result structures used by the document engine
and the BuildWise tools.

Every piece of document content carries a SourceReference so Claude can cite
document ID, revision, section and page (or sheet and row) in its answers.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, computed_field, model_validator

ToolStatus = Literal["found", "not_found", "invalid_input", "error"]


class SourceReference(BaseModel):
    """
    Location of a piece of content inside the OIC dataset
    """
    model_config = ConfigDict(extra="forbid")

    file_name: str
    document_id: str = Field(
        description="Controlled document ID, or the file stem for spreadsheets."
    )
    revision: str | None = None
    page: int | None = None
    section: str | None = Field(
        default=None,
        description="Numbered section of a PDF page, e.g. '2'."
    )
    sheet: str | None = None
    row: int | None = None

    @model_validator(mode="before")
    @classmethod
    def drop_computed_citation(cls, data):
        # citation is derived, so accept it when re-validating a dumped result.
        if isinstance(data, dict) and "citation" in data:
            data = {key: value for key, value in data.items() if key != "citation"}
        return data

    @computed_field
    @property
    def citation(self) -> str:
        if self.sheet:
            citation = f"{self.document_id} / {self.sheet}"
            return f"{citation} row {self.row}" if self.row is not None else citation

        parts = [self.document_id]
        if self.revision:
            parts.append(f"Rev {self.revision}")
        if self.section:
            parts.append(f"§{self.section}")

        citation = " ".join(parts)
        return f"{citation}, p.{self.page}" if self.page else citation


class DocumentChunk(BaseModel):
    """
    One citable unit: a numbered PDF section or a spreadsheet row
    """
    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    text: str
    source: SourceReference
    fields: dict[str, str] = Field(
        default_factory=dict,
        description="Column header to cell value, for spreadsheet rows only."
    )
    tags: list[str] = Field(
        default_factory=list,
        description="Equipment the whole document is about, e.g. a datasheet's tag."
    )


class SourceRecord(BaseModel):
    """
    A structured spreadsheet row returned by a tool
    """
    model_config = ConfigDict(extra="forbid")

    fields: dict[str, str]
    source: SourceReference


class DocumentExcerpt(BaseModel):
    """
    A text excerpt returned by a tool
    """
    model_config = ConfigDict(extra="forbid")

    text: str
    source: SourceReference
    score: float | None = None


class EquipmentLookupResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: ToolStatus
    equipment_tag: str
    message: str
    records: list[SourceRecord] = Field(default_factory=list)
    excerpts: list[DocumentExcerpt] = Field(default_factory=list)


class TechnicalQueryResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: ToolStatus
    query_id: str
    message: str
    record: SourceRecord | None = None
    status_meaning: str | None = None


class DocumentSearchResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: ToolStatus
    search_query: str
    message: str
    results: list[DocumentExcerpt] = Field(default_factory=list)
