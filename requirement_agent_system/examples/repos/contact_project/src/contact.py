"""Contact domain model."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Contact:
    name: str
    phone: str
    email: str = ""

