"""Evaluate short arithmetic expressions over the numbers supplied in a packet."""

from decimal import Decimal, DecimalException, ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_UP, localcontext
from functools import reduce
import operator


def _round(xs):
    number, places = xs
    if places < 0 or places > 6 or places != places.to_integral_value():
        raise ValueError("Rounding requires 0 through 6 decimal places.")
    return number.quantize(Decimal(1).scaleb(-int(places)), rounding=ROUND_HALF_UP)


OPERATIONS = {
    "add": (2, 8, lambda xs: sum(xs, Decimal(0))),
    "sub": (2, 2, lambda xs: xs[0] - xs[1]),
    "mul": (2, 8, lambda xs: reduce(operator.mul, xs)),
    "div": (2, 2, lambda xs: xs[0] / xs[1]),
    "abs": (1, 1, lambda xs: abs(xs[0])),
    "min": (2, 8, min),
    "max": (2, 8, max),
    "round": (2, 2, _round),
    "ceil": (1, 1, lambda xs: xs[0].to_integral_value(rounding=ROUND_CEILING)),
    "floor": (1, 1, lambda xs: xs[0].to_integral_value(rounding=ROUND_FLOOR)),
}
CONSTANTS = ("0", "1", "2", "3", "4", "5", "6", "10", "12", "100", "1000", "10000", "100000", "1000000", "1000000000")


def evaluate_formula(formula, measurements):
    """Return a Decimal and the set of observations used by the expression."""
    if formula is None:
        return None, set()
    used = set()
    remaining = 32

    def visit(node, depth):
        nonlocal remaining
        remaining -= 1
        if remaining < 0 or depth > 10 or not isinstance(node, dict):
            raise ValueError("Formula exceeds its expression bounds or has an invalid node.")
        if set(node) == {"ref"}:
            reference = node["ref"]
            if not isinstance(reference, str) or reference not in measurements:
                raise ValueError("Formula cites an unknown measurement.")
            used.add(reference)
            return Decimal(measurements[reference]["value"])
        if set(node) == {"const"} and node["const"] in CONSTANTS:
            return Decimal(node["const"])
        operation = node.get("op")
        args = node.get("args")
        if set(node) != {"op", "args"} or not isinstance(operation, str) or operation not in OPERATIONS:
            raise ValueError("Formula uses an unsupported operation or constant.")
        minimum, maximum, calculate = OPERATIONS[operation]
        if not isinstance(args, list) or not minimum <= len(args) <= maximum:
            raise ValueError("Formula uses the wrong number of operands.")
        return calculate([visit(child, depth + 1) for child in args])

    try:
        with localcontext() as ctx:
            ctx.prec = 50
            ctx.Emax = 100
            ctx.Emin = -100
            result = visit(formula, 1)
    except DecimalException as exc:
        raise ValueError("Formula arithmetic is undefined or out of bounds.") from exc
    if not used or not result.is_finite():
        raise ValueError("A numeric formula must use an observed measurement.")
    return result, used
