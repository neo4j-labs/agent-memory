"""Structured response models used by session distillation."""

from typing import Literal

from pydantic import BaseModel, Field

# --- what the LLM returns ---------------------------------------------------
#
# Every field is required and none has a default: OpenAI's strict structured
# output mode accepts only such schemas.


class FactStatement(BaseModel):
    """One thing a message says is true."""

    statement: str = Field(description="One self-contained sentence stating the fact.")
    subject: str = Field(description="What the fact is about.")
    attribute: str = Field(description="What is said about the subject, in a few words.")
    value: str = Field(description="The value stated.")
    date: str | None = Field(
        description="The calendar date the fact refers to, YYYY-MM-DD, or null when it has none."
    )
    denial: bool = Field(
        description="True when the fact says the user has never done, does not have "
        "or does not use something."
    )


class PreferenceStatement(BaseModel):
    """One preference or standing instruction a message gives."""

    kind: Literal["instruction", "preference"] = Field(
        description="'instruction' for a standing rule on how to respond; else 'preference'."
    )
    category: str = Field(description="A short topic, e.g. 'response format'.")
    statement: str = Field(description="One self-contained sentence.")


class MessageStatements(BaseModel):
    """Everything worth remembering from one message."""

    facts: list[FactStatement]
    preferences: list[PreferenceStatement]


class DecisionStatement(BaseModel):
    """One choice the user commits to, or is weighing, in a message."""

    statement: str = Field(description="One self-contained sentence stating the decision.")
    chosen: str = Field(description="What was chosen, in a few words.")
    alternatives: list[str] = Field(
        description="Other options the exchange names that the user passed over; may be empty."
    )
    reason: str | None = Field(description="Why, in a few words, when the user says; else null.")
    status: Literal["considering", "decided"] = Field(
        description="'decided' when the user commits to the choice; 'considering' while weighing it."
    )
    date: str | None = Field(
        description="The date the choice takes effect or the chosen thing happens, "
        "YYYY-MM-DD, or null when none is stated."
    )


class MessageStatementsAndDecisions(BaseModel):
    """Everything worth remembering from one message, decisions included."""

    facts: list[FactStatement]
    preferences: list[PreferenceStatement]
    decisions: list[DecisionStatement]


class FactRelation(BaseModel):
    """How one new fact relates to one earlier fact."""

    new: int = Field(description="Number of the NEW statement.")
    earlier: int = Field(description="Number of the EARLIER statement.")
    relation: Literal["update", "same"]


class DenialConflict(BaseModel):
    """One thing the user said that conflicts with a denial."""

    source: Literal["statement", "message"] = Field(
        description="Whether the conflict is with a numbered STATEMENT or a numbered MESSAGE."
    )
    number: int = Field(description="Its number in that list.")
    said: str = Field(
        description="One sentence, in the third person, stating what the user said "
        "there that conflicts with the denial."
    )


class DenialConflicts(BaseModel):
    """What conflicts with a denial."""

    conflicts: list[DenialConflict]


class FactRelations(BaseModel):
    """The related pairs among the statements shown."""

    relations: list[FactRelation]
