"""
Rapid evaluating CMIP data
"""

import importlib.metadata
import os
from pathlib import Path
from typing import Any

from loguru import logger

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
from climate_ref_pmp.diagnostics import ENSO, AnnualCycle, ExtratropicalModesOfVariability

__version__ = importlib.metadata.version("climate-ref-pmp")

_REGISTRY_NAME = "pmp-climatology"

_THREAD_LIMIT_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)

# Conservative default for ~10% improvement over a single thread
# Without a default BLAS will take as many CPUs as available
_DEFAULT_THREAD_LIMIT = "2"


# Create the PMP diagnostics provider
# PMP uses a conda environment to run the diagnostics
class PMPDiagnosticProvider(CondaDiagnosticProvider):
    """
    Provider for PMP diagnostics.
    """

    references = ("10.5194/gmd-17-3919-2024",)
    """Lee and others, 2024: Systematic and objective evaluation of Earth system models: PMP version 3."""

    results_exclude = (
        # Input timeseries the ENSO driver joins into one file for EnsoMetrics, a full copy of the input data
        "ref_landmask/*_concatenated_*.nc",
        # The join's temporary file, which is only left behind if the worker is killed mid-write
        "ref_landmask/*.tmp",
    )

    def configure(self, config: Any) -> None:
        """Configure the provider."""
        super().configure(config)
        self.env_overrides["PCMDI_CONDA_EXE"] = str(self.conda_exe_path)
        # This is a workaround for a fatal error in internal_Finalize of MPICH
        # when running in a conda environment on MacOS.
        # It is not clear if this is a bug in MPICH or a problem with the conda environment.
        if "FI_PROVIDER" not in os.environ:  # pragma: no branch
            logger.debug("Setting env variable 'FI_PROVIDER=tcp'")
            self.env_overrides["FI_PROVIDER"] = "tcp"

        # If any budgets are set, don't set default values
        if not any(name in os.environ for name in _THREAD_LIMIT_VARS):
            logger.debug(f"Limiting threads to {_DEFAULT_THREAD_LIMIT}")
            for name in _THREAD_LIMIT_VARS:
                self.env_overrides[name] = _DEFAULT_THREAD_LIMIT

        # Dask's threaded scheduler can deadlock on xarray's CombinedLock (pydata/xarray#11645).
        # Remove once a released xarray includes that fix.
        if "DASK_SCHEDULER" not in os.environ:
            self.env_overrides["DASK_SCHEDULER"] = "synchronous"

    def fetch_data(self, config: Any) -> None:
        """Fetch PMP climatology data."""
        registry = dataset_registry_manager[_REGISTRY_NAME]
        fetch_all_files(registry, _REGISTRY_NAME, output_dir=None)

    def validate_setup(self, config: Any) -> bool:
        """Validate conda environment and data checksums."""
        # First check conda environment
        if not super().validate_setup(config):
            return False

        # Then check data checksums
        registry = dataset_registry_manager[_REGISTRY_NAME]
        errors = validate_registry_cache(registry, _REGISTRY_NAME)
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

        Adds the directory of the PMP climatology registry as ``registry:pmp-climatology/``
        to the directories of the parent class,
        which cover the parameter files and drivers in this package and the conda environment.
        Climatologies that are inputs of an execution are named by their dataset instead,
        because the directory of an input dataset is longer and replaced first.
        """
        roots = super().provenance_roots()
        registry = dataset_registry_manager[_REGISTRY_NAME]
        roots[f"{registry.abspath}/"] = registry_reference(_REGISTRY_NAME)  # type: ignore[attr-defined]
        return roots

    def get_data_path(self) -> Path | None:
        """Get the path where PMP data is cached."""
        return resolve_cache_dir(_REGISTRY_NAME)

    def data_to_ingest(self, config: Any) -> list[DataIngestRequest]:
        """Request ingestion of the fetched PMP climatology data."""
        data_path = self.get_data_path()
        if data_path is None or not data_path.exists():
            logger.warning(
                f"PMP data path does not exist. Run `ref providers setup --provider {self.slug}` first."
            )
            return []

        climatology_path = data_path / "PMP_obs4MIPsClims"
        if not climatology_path.exists():
            logger.warning(f"PMP climatology data not found at {climatology_path}")
            return []

        return [DataIngestRequest(SourceDatasetType.PMPClimatology, climatology_path)]


provider = PMPDiagnosticProvider("PMP", __version__)


# Annual cycle diagnostics and metrics
provider.register(AnnualCycle())

# ENSO diagnostics and metrics
# provider.register(ENSO("ENSO_perf"))  # Assigned to ESMValTool
provider.register(ENSO("ENSO_tel"))
provider.register(ENSO("ENSO_proc"))

# Extratropical modes of variability diagnostics and metrics
provider.register(ExtratropicalModesOfVariability("PDO"))
provider.register(ExtratropicalModesOfVariability("NPGO"))
provider.register(ExtratropicalModesOfVariability("NAO"))
provider.register(ExtratropicalModesOfVariability("NAM"))
provider.register(ExtratropicalModesOfVariability("PNA"))
provider.register(ExtratropicalModesOfVariability("NPO"))
provider.register(ExtratropicalModesOfVariability("SAM"))


dataset_registry_manager.register(
    "pmp-climatology",
    base_url=DATASET_URL,
    package="climate_ref_pmp.dataset_registry",
    resource="pmp_climatology.txt",
    source_type=SourceDatasetType.PMPClimatology,
    use_case=RegistryUseCase.reference,
)
