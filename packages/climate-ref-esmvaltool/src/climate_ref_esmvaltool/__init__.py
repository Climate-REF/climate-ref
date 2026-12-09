"""
Rapid evaluating CMIP data with ESMValTool.
"""

from pathlib import Path
from typing import Any

import pooch
from loguru import logger

import climate_ref_esmvaltool.diagnostics
from climate_ref_core.data import resolve_cache_dir
from climate_ref_core.dataset_registry import (
    DATASET_URL,
    RegistryUseCase,
    dataset_registry_manager,
    fetch_all_files,
    validate_registry_cache,
)
from climate_ref_core.provenance import registry_reference
from climate_ref_core.providers import CondaDiagnosticProvider, DataIngestRequest
from climate_ref_core.source_types import SourceDatasetType
from climate_ref_esmvaltool._version import __version__
from climate_ref_esmvaltool.diagnostics.base import _DATASETS_REGISTRY_NAME, registry_data_root
from climate_ref_esmvaltool.recipe import (
    _ESMVALCORE_URL,
    _ESMVALTOOL_URL,
    _RECIPES_REGISTRY_NAME,
    _RECIPES_URL,
)


class ESMValToolProvider(CondaDiagnosticProvider):
    """Provider for ESMValTool diagnostics."""

    references = ("10.5194/gmd-13-1179-2020",)
    """Righi and others, 2020: ESMValTool v2.0, technical overview."""

    results_exclude = (
        # Preprocessed input data, which ESMValCore only deletes after a successful run
        "executions/*/preproc/*",
        # Sampled every second, these can grow to tens of MB
        "executions/*/resource_usage.txt",
    )

    def fetch_data(self, config: Any) -> None:
        """Fetch ESMValTool reference data."""
        for registry_name in [_DATASETS_REGISTRY_NAME, _RECIPES_REGISTRY_NAME]:
            registry = dataset_registry_manager[registry_name]
            fetch_all_files(registry, registry_name, output_dir=None)

    def data_to_ingest(self, config: Any) -> list[DataIngestRequest]:
        """
        Request ingestion of the fetched ESMValTool reference data.

        A diagnostic that declares an `esmvaltool-reference` requirement
        selects its reference data from the catalog,
        so the downloaded files have to be ingested before the solver can find them.
        """
        reference_path = registry_data_root()
        if not reference_path.exists():
            logger.warning(
                f"No ESMValTool reference data has been fetched to {reference_path}, "
                "so there is nothing to ingest. "
                f"Fetch it with `ref datasets fetch-data --registry {_DATASETS_REGISTRY_NAME}`."
            )
            return []

        return [DataIngestRequest(SourceDatasetType.ESMValToolReference, reference_path)]

    def validate_setup(self, config: Any) -> bool:
        """Validate conda environment and data checksums."""
        # First check conda environment
        if not super().validate_setup(config):
            return False

        # Then check data checksums
        errors = []
        for registry_name in [_DATASETS_REGISTRY_NAME, _RECIPES_REGISTRY_NAME]:
            errors.extend(validate_registry_cache(dataset_registry_manager[registry_name], registry_name))
        if errors:
            for error in errors:
                logger.error(f"{self.slug} validation failed: {error}")
            logger.error(
                f"Data for {self.slug} is missing or corrupted. "
                f"Please run `ref providers setup --provider {self.slug}` to fetch data."
            )
            return False
        return True

    def provenance_roots(self) -> dict[str, str]:
        """
        Absolute directories of this provider's software and data, mapped to portable references.

        Adds the directory of the ESMValTool reference data registry as
        ``registry:esmvaltool-datasets/``, so that a reference file ESMValTool read from it
        is identified by its registry key, to the directories of the parent class.
        """
        roots = super().provenance_roots()
        roots[f"{registry_data_root().parent}/"] = registry_reference(_DATASETS_REGISTRY_NAME)
        return roots

    def get_data_path(self) -> Path | None:
        """Get the path where ESMValTool data is cached."""
        return resolve_cache_dir("esmvaltool")


# Initialise the diagnostics manager.
provider = ESMValToolProvider(
    "ESMValTool",
    __version__,
)
provider.pip_packages = [_ESMVALTOOL_URL, _ESMVALCORE_URL]

# Register the diagnostics.
for _diagnostic_cls_name in climate_ref_esmvaltool.diagnostics.__all__:
    _diagnostic_cls = getattr(climate_ref_esmvaltool.diagnostics, _diagnostic_cls_name)
    provider.register(_diagnostic_cls())

# Register OBS, OBS6, and raw data as ESMValTool reference datasets.
#
# data.txt mixes OBS/OBS6 Tier2/3, native6 raw ERA5 and an obs4MIPs GPCP-V2.3 subset.
# The ESMValCore-DRS adapter (`ESMValToolReferenceDatasetAdapter`) reads metadata from the DRS path
# rather than the file contents, so the whole registry ingests as the `esmvaltool-reference` source type.
# Declaring an `esmvaltool-reference` data requirement only gives the files the solver selected.
dataset_registry_manager.register(
    name=_DATASETS_REGISTRY_NAME,
    base_url=DATASET_URL,
    package="climate_ref_esmvaltool.dataset_registry",
    resource="data.txt",
    cache_name=_DATASETS_REGISTRY_NAME.replace("-", "/"),
    source_type=SourceDatasetType.ESMValToolReference,
    use_case=RegistryUseCase.reference,
)
# Register the ESMValTool recipes.
dataset_registry_manager.register(
    name=_RECIPES_REGISTRY_NAME,
    base_url=_RECIPES_URL,
    package="climate_ref_esmvaltool",
    resource="recipes.txt",
    cache_name=_RECIPES_REGISTRY_NAME.replace("-", "/"),
    legacy_cache_dirs=[
        # As of v0.12.3, cached under pooch.os_cache("climate_ref_esmvaltool").
        Path(pooch.os_cache("climate_ref_esmvaltool"))
    ],
    use_case=RegistryUseCase.support,
)
