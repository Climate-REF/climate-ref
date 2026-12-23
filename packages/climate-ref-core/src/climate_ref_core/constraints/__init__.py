"""
Dataset selection constraints.

A constraint checks or changes the group of datasets selected for a potential execution.

Only the names in ``__all__`` are public.
The other modules in this package are internal and may change without notice.
"""

from climate_ref_core.constraints._base import (
    ConstraintFailure,
    ConstraintResult,
    ExplainingConstraint,
    GroupConstraint,
    apply_constraint,
)
from climate_ref_core.constraints._facets import IgnoreFacets, RequireFacets, SelectPreferredFacet
from climate_ref_core.constraints._grids import GridPreference, PreferNativeGrid, SelectSingleGrid
from climate_ref_core.constraints._members import SelectFirstMember
from climate_ref_core.constraints._related import AddParentDataset, AddSupplementaryDataset
from climate_ref_core.constraints._time import (
    PartialDateTime,
    RequireContiguousTimerange,
    RequireOverlappingTimerange,
    RequireTimerange,
)

__all__ = [
    "AddParentDataset",
    "AddSupplementaryDataset",
    "ConstraintFailure",
    "ConstraintResult",
    "ExplainingConstraint",
    "GridPreference",
    "GroupConstraint",
    "IgnoreFacets",
    "PartialDateTime",
    "PreferNativeGrid",
    "RequireContiguousTimerange",
    "RequireFacets",
    "RequireOverlappingTimerange",
    "RequireTimerange",
    "SelectFirstMember",
    "SelectPreferredFacet",
    "SelectSingleGrid",
    "apply_constraint",
]
