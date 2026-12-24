"""What the /exam routes accept and return."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

Style = Literal["keyword", "natural", "reworded", "two_passage", "unanswerable"]
Origin = Literal["machine", "approved", "user"]
Status = Literal["active", "needs_checking", "dropped", "retired"]
QuestionText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=3, max_length=1000)]


class _Request(BaseModel):
    model_config = ConfigDict(extra="forbid")


class BuildRequest(_Request):
    target: int = Field(default=150, ge=10, le=600, description="Questions the exam should hold when it is done.")
    minutes: float = Field(default=60, gt=0, le=720)
    use_model: bool = Field(default=True, description="Off writes simple questions from sentence patterns.")


class RunRequest(_Request):
    kind: Literal["check", "tune"]
    minutes: float = Field(default=60, gt=0, le=720)
    answers: bool = Field(default=False, description="Check only: also have the model answer each question.")
    write_new: bool = Field(default=True, description="Check only: write a few questions for new or changed text.")


class NewQuestion(_Request):
    text: QuestionText
    answerable: bool = True
    answer: str = Field(default="", max_length=1000)
    document_id: str | None = Field(default=None, max_length=256)
    quote: str = Field(default="", max_length=4000, description="The words in the document that answer it.")


class QuestionEdit(_Request):
    text: QuestionText | None = None
    answer: str | None = Field(default=None, max_length=1000)
    quote: str | None = Field(default=None, max_length=4000, description="Point the question at these words instead.")
    approved: bool | None = None
    dropped: bool | None = None


class ExamSettings(_Request):
    check_on_change: bool = Field(description="Search again for the affected questions when documents change. No model.")
    write_on_change: bool = Field(description="Also write questions for new text, which uses the local model.")


class JobView(BaseModel):
    id: str
    kind: Literal["build", "check", "tune"]
    status: Literal["running", "finished", "cancelled", "out_of_time", "failed"]
    stage: str
    done: int
    total: int
    message: str
    started_at: float
    finished_at: float | None
    seconds: float
    model_calls: int
    model_seconds: float
    run_id: str | None


class Place(BaseModel):
    """Words in a document that answer a question."""

    document_id: str
    title: str
    quote: str
    found: bool = Field(description="The words still stand in the document.")
    start: int | None = Field(description="Where they stand first in the stored text now. Not kept, it can move.")
    end: int | None
    part: int = Field(description="0 for most questions. A two-passage question needs one place from part 0 and one from 1.")
    found_by: Literal["writer", "user", "rules", "model"]


class QuestionView(BaseModel):
    id: str
    fact_id: str = Field(description="Wordings of the same question share this.")
    text: str
    style: Style
    answer: str
    answerable: bool
    source: Origin
    split: Literal["practice", "sealed"]
    status: Status
    reason: str
    held_out: bool = Field(description="Unanswerable because its own document is hidden while it is asked.")
    document_id: str | None
    places: list[Place]
    redacted: bool = Field(description="Private data was removed from what is shown. The stored text is unchanged.")
    created_at: float


class QuestionPage(BaseModel):
    total: int
    questions: list[QuestionView]


class Counts(BaseModel):
    active: int
    answerable: int
    unanswerable: int
    practice: int
    sealed: int
    documents: int
    by_style: dict[str, int]
    by_source: dict[str, int]
    not_in_use: dict[str, int] = Field(description="Questions that were dropped, retired or need checking.")


class SealedState(BaseModel):
    answerable: int
    documents: int
    uses_left: int
    ready: bool
    short_of: str = Field(description="What is missing before a comparison can prove anything, or empty.")


class ExamOverview(BaseModel):
    counts: Counts
    sealed: SealedState
    weak: bool = Field(description="Some questions came from sentence patterns, so results can only suggest a change.")
    model: str | None
    model_note: str
    model_calls: int = Field(description="Calls to the local model since the exam was started.")
    model_seconds: float
    model_calls_per_question: float | None
    passages_skipped: dict[str, int]
    settings: ExamSettings
    job: JobView | None
    last_check: RunSummary | None
    last_tuning: RunSummary | None
    note: str


class Basis(BaseModel):
    machine: int
    approved: int
    user: int


class RunSummary(BaseModel):
    id: str
    kind: Literal["check", "tune"]
    status: Literal["running", "finished", "stopped", "failed"]
    created_at: float
    trigger: str
    seconds: float
    model_calls: int
    verdict: Literal["better", "cheaper_and_not_worse", "not_proven", "worse"] | None = None
    reason: str = Field(default="", description="The result in one plain sentence.")
    basis: Basis = Field(description="Who wrote the questions this result rests on.")
    note: str
    can_apply: bool = False
    applied_at: float | None = None
    undone_at: float | None = None


class SetupResult(BaseModel):
    id: str
    label: str
    changes: dict[str, str | int | float | bool]
    score: float = Field(description="Mean reciprocal rank on the practice questions, 0 to 1.")
    found: int
    questions: int
    challenger: bool


class ComparisonView(BaseModel):
    questions: int
    documents: int
    gain: float = Field(description="Change in mean reciprocal rank, new setup minus current.")
    low: float = Field(description="Low end of the interval: a true gain below this is unlikely (1.7% or less).")
    high: float
    p_value: float
    wins: int
    losses: int
    ties: int
    detectable: float | None = Field(
        description="The smallest gain this many questions would reliably show. Empty when there is nothing to work it out from.")


class RefusalResult(BaseModel):
    """How many questions with no answer in the documents each setup answered anyway."""

    questions: int
    before: int
    after: int
    allowed_rise: float


class ChangedQuestion(BaseModel):
    question_id: str
    text: str = Field(description="Empty when the question was deleted with its document.")
    split: Literal["practice", "sealed"] | None
    before: float
    after: float


class GroupResult(BaseModel):
    label: str
    answerable: int
    found: int
    score: float | None
    unanswerable: int
    right: int | None = None
    wrong: int | None = None
    refused: int | None = None
    correctly_refused: int | None = None


class CheckResults(BaseModel):
    all: GroupResult
    by_style: list[GroupResult]
    by_source: list[GroupResult]
    by_overlap: list[GroupResult]


class DocumentChanges(BaseModel):
    added: int
    replaced: int
    removed: int
    questions_deleted: int
    questions_set_aside: int = Field(description="Their quoted words are gone, so they need checking.")
    questions_kept: int
    questions_written: int


class QuestionRef(BaseModel):
    question_id: str
    text: str


class RunView(RunSummary):
    # A tuning run.
    setups: list[SetupResult] = []
    challenger: str | None = None
    compared_on: Literal["practice", "sealed"] | None = None
    score_before: float | None = Field(default=None, description="Current setup, on the questions compared on.")
    score_after: float | None = None
    comparison: ComparisonView | None = None
    user_comparison: ComparisonView | None = None
    refusals: RefusalResult | None = None
    changed_questions: list[ChangedQuestion] = []
    undecided: int = Field(default=0, description="Passages nothing could judge. They count as not answering.")
    # A check.
    compared_with: str | None = None
    now_found: list[QuestionRef] = []
    now_missed: list[QuestionRef] = []
    asked_again: int | None = None
    documents: DocumentChanges | None = None
    results: CheckResults | None = None


ExamOverview.model_rebuild()
