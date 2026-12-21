"""
Catalogs of dataset metadata, independent of the REF database and executor.

Only the names in ``__all__`` are public.
The other modules in this package are internal and may change without notice.
"""

from climate_ref_core.catalog._model import Catalog, CatalogSource, DatasetCollection

__all__ = ["Catalog", "CatalogSource", "DatasetCollection"]
