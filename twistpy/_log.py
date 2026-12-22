# Copyright (C) 2022 The TwistPy Developers
"""Progress messages shown to the user."""


def report(message: str, *, verbose: bool = True) -> None:
    """Print a progress message.

    Parameters
    ----------
    message : :obj:`str`
        Message to print.
    verbose : :obj:`bool`, default=True
        The message is only printed if this is set to True.
    """
    if verbose:
        print(message)  # noqa: T201
