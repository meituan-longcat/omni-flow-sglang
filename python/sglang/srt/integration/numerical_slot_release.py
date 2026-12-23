"""Startup declarations for SGLang numerical row recycling, never MM release."""


def numerical_slot_method(function):
    """Declare the actual method as a numerical-only slot/tensor operation.

    An override must explicitly make its own declaration. Inheriting an
    unchanged implementation preserves the declaration; instance replacement
    does not inherit one from the base class.
    """
    function.__omni_numerical_slot_method__ = function
    return function
