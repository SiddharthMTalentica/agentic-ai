"""A simple calculator tool for one or two arithmetic operations."""

import math
from typing import Literal

from langchain_core.tools import tool
from pydantic import BaseModel, Field

Operation = Literal["add", "subtract", "multiply", "divide"]


class CalculatorInput(BaseModel):
    first_number: float = Field(
        description="The left-hand number. For 12 minus 8, use 12."
    )
    operation: Operation = Field(description="The first arithmetic operation.")
    second_number: float = Field(
        description="The right-hand number. For 12 minus 8, use 8."
    )
    additional_operations: str | None = Field(
        default=None,
        description=(
            "Optional comma-separated operations after the first, "
            "for example 'divide 2'."
        ),
        max_length=200,
    )


class CalculatorError(ValueError):
    """Raised when a calculation cannot be completed."""


def _apply_operation(first: float, operation: Operation, second: float) -> float:
    if not math.isfinite(first) or not math.isfinite(second):
        raise CalculatorError("Inputs must be finite numbers.")

    if operation == "add":
        result = first + second
    elif operation == "subtract":
        result = first - second
    elif operation == "multiply":
        result = first * second
    elif operation == "divide":
        if second == 0:
            raise CalculatorError("Cannot divide by zero.")
        result = first / second
    else:
        raise CalculatorError(f"Unsupported operation: {operation}")

    if not math.isfinite(result):
        raise CalculatorError("The result is outside the supported numeric range.")
    return result


@tool(args_schema=CalculatorInput)
def calculator(
    first_number: float,
    operation: Operation,
    second_number: float,
    additional_operations: str | None = None,
) -> str:
    """Calculate one operation and optionally apply more operations."""
    result = _apply_operation(first_number, operation, second_number)

    if not additional_operations:
        return str(result)

    steps = additional_operations.split(",")
    if len(steps) > 9:
        raise CalculatorError("A maximum of 10 operations is allowed.")

    for step in steps:
        parts = step.split()
        if len(parts) != 2:
            raise CalculatorError(
                "Each additional step must contain an operation and one number, "
                "for example 'divide 2'."
            )

        operation, operand_text = parts
        try:
            operand = float(operand_text)
        except ValueError as error:
            raise CalculatorError(f"Invalid number: {operand_text}") from error

        result = _apply_operation(result, operation, operand)

    return str(result)
