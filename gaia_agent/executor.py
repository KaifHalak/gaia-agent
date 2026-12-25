"""
Runs the agent's code, with a few extra doors closed.

smolagents already limits imports and blocks names like __globals__. Two ways around that
remain, so we check every snippet before it runs:
    1. str.format reads hidden attributes written INSIDE the text, ie
       "{0.__globals__}".format(some_function). That is enough to read our keys.
    2. Names such as gi_frame and re._cache lead into the insides of the running program.
"""

import ast

from smolagents import LocalPythonExecutor
from smolagents.local_python_executor import InterpreterError, nodunder_getattr


# =====================================================================
# Settings
# =====================================================================

FORMAT_METHODS = ["format", "format_map"]

# A generator or coroutine holds a "frame", which gives access to the running program.
FRAME_ATTRIBUTES = [
    "gi_frame", "gi_code", "cr_frame", "cr_code", "ag_frame", "ag_code",
    "f_back", "f_builtins", "f_code", "f_globals", "f_locals", "tb_frame", "tb_next",
]

# These start with "_" but are normal, documented methods of namedtuple.
ALLOWED_PRIVATE_NAMES = ["_asdict", "_fields", "_make", "_replace"]


# =====================================================================
# The rules
# =====================================================================

def find_forbidden_reason(name):
    """Check the name of an attribute.

    Returns:
        Why the name may not be used (str), or None when it is fine.
    """
    if name in FORMAT_METHODS:
        return f"'{name}' is not allowed. Use an f-string instead, ie f\"{{value:.2f}}\""
    if name in FRAME_ATTRIBUTES:
        return f"'{name}' is not allowed"
    if name.startswith("_") and name not in ALLOWED_PRIVATE_NAMES:
        return f"'{name}' is not allowed, because names starting with '_' are private"

    return None


def check_attribute_name(name):
    """Make sure a name given to getattr or setattr is allowed.

    Returns:
        The name as a plain str.
    """
    if not isinstance(name, str):
        raise InterpreterError("The attribute name must be a text")

    # The agent can make its own kind of str that lies when compared, so we copy it into a
    # normal str first.
    plain_name = str.__str__(name)

    reason = find_forbidden_reason(plain_name)
    if reason is not None:
        raise InterpreterError(reason)

    return plain_name


def guarded_getattr(value, name, default=None):
    """Replaces the getattr of smolagents, with the same rules as for value.name."""
    return nodunder_getattr(value, check_attribute_name(name), default)


def guarded_setattr(value, name, new_value):
    """Replaces setattr, with the same rules as for value.name = new_value."""
    setattr(value, check_attribute_name(name), new_value)


def find_forbidden_code(syntax_tree):
    """Look through every part of a snippet.

    Returns:
        Why the snippet may not run (str), or None when it is fine.
    """
    for node in ast.walk(syntax_tree):
        names = []
        if isinstance(node, ast.Attribute):
            # "__init__" is needed by classes (super().__init__()) and opens nothing.
            if node.attr != "__init__":
                names = [node.attr]
        elif isinstance(node, ast.ImportFrom):
            names = [alias.name for alias in node.names]

        for name in names:
            if name == "*":
                return "'import *' is not allowed. Import the names you need one by one"

            reason = find_forbidden_reason(name)
            if reason is not None:
                return reason

    return None


# =====================================================================
# The executor
# =====================================================================

class GuardedPythonExecutor(LocalPythonExecutor):
    """The LocalPythonExecutor of smolagents, plus the checks above."""

    def __init__(self, additional_authorized_imports, timeout_seconds):
        # additional_functions are added AFTER the built-in ones, so ours replace them.
        replacement_functions = {
            "getattr": guarded_getattr,
            "setattr": guarded_setattr,
            "format": format,  # format(value, ".2f") is safe: it cannot read attributes
        }
        super().__init__(
            additional_authorized_imports,
            additional_functions=replacement_functions,
            timeout_seconds=timeout_seconds,
        )

    def __call__(self, code_action):
        """Check the snippet, then run it.

        Raises:
            InterpreterError: the agent sees it as a normal step error, and carries on.
        """
        try:
            syntax_tree = ast.parse(code_action)
        except SyntaxError:
            return super().__call__(code_action)  # smolagents reports the syntax error

        reason = find_forbidden_code(syntax_tree)
        if reason is not None:
            # Otherwise the printed output of the PREVIOUS step would be shown again.
            self.state["_print_outputs"] = ""
            raise InterpreterError(reason)

        return super().__call__(code_action)
