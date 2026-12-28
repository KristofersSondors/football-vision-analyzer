"""Participant appearance and team classification."""

from .identity import (
    IdentitySwapEvent,
    ReciprocalTeamSwapResolver,
    TeamEvidence,
)
from .kit_color import KitColorTeamClassifier
from .roles import GoalkeeperRoleAssigner

__all__ = [
    "GoalkeeperRoleAssigner",
    "IdentitySwapEvent",
    "KitColorTeamClassifier",
    "ReciprocalTeamSwapResolver",
    "TeamEvidence",
]
