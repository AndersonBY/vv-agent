"""Closed content label values shared by tool declarations and S1 content references."""

from enum import StrEnum


class SourceKind(StrEnum):
    SYSTEM = "system"
    USER = "user"
    INTERNAL = "internal"
    UNTRUSTED = "untrusted"


class Classification(StrEnum):
    PUBLIC = "public"
    INTERNAL = "internal"
    CONFIDENTIAL = "confidential"
    RESTRICTED = "restricted"
