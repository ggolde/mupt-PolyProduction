"""Exceptions raised while building and querying polymer repeat units"""


#region Connectors
class ConnectorError(ValueError):
    """Raised when a unit's free Connectors don't carry valid markers"""


class ConventionError(ValueError):
    """Raised when connector conventions are invalid, or don't hold for a unit"""


#region Lexicon
class LexiconError(Exception):
    """Base class for errors raised while building or querying a lexicon"""


class UnknownUnitError(LexiconError, LookupError):
    """Raised when a unit label isn't in a lexicon"""


class UnknownAxisError(LexiconError, LookupError):
    """Raised when an isomerism axis isn't defined for a unit"""


class IsomerValueError(LexiconError, ValueError):
    """Raised when a value isn't in an isomerism axis's domain"""


class NoMatchingIsomerError(LexiconError, LookupError):
    """Raised when a query matches no isomer"""


class AmbiguousIsomerError(LexiconError, LookupError):
    """Raised when a query expected to match one isomer matches several"""
