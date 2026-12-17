"""Pydantic models describing the project's input and output data."""

from typing import Literal, Any

from pydantic import BaseModel, ConfigDict


__all__ = [
    "ParameterSpec",
    "TestCase",
    "FunctionDefinition",
    "FunctionCall"
]


class ParameterSpec(BaseModel):
    """The declared type of a function parameter or return value."""

    type: Literal["string", "number", "integer", "boolean"]


class TestCase(BaseModel):
    """One prompt from the test input file."""

    model_config = ConfigDict(extra="ignore")

    prompt: str


class FunctionDefinition(BaseModel):
    """One callable function exposed to the model."""

    model_config = ConfigDict(extra="ignore")
    name: str
    description: str
    parameters: dict[str, ParameterSpec]
    returns: ParameterSpec | None = None


class FunctionCall(BaseModel):
    """One function call produced for a user prompt."""

    model_config = ConfigDict(extra="forbid")
    prompt: str
    name: str
    parameters: dict[str, Any]
