import copy
import fnmatch
import shutil
from abc import abstractmethod
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any, ClassVar

import netCDF4
import numpy as np
import pandas
import xarray as xr
import yaml
from loguru import logger

from climate_ref_core.citations import CitationEntry
from climate_ref_core.dataset_registry import dataset_registry_manager
from climate_ref_core.datasets import ExecutionDatasetCollection, SourceDatasetType
from climate_ref_core.diagnostics import (
    CommandLineDiagnostic,
    ExecutionDefinition,
    ExecutionResult,
)
from climate_ref_core.metric_values.typing import MetricValueKind, SeriesMetricValue
from climate_ref_core.provenance import (
    STEP_LOG,
    ActivityRecord,
    ExecutionProvenance,
    ProvenanceStep,
    provenance_step,
    provider_agent,
)
from climate_ref_core.pycmec.metric import CMECMetric, MetricCV
from climate_ref_core.pycmec.output import CMECOutput, OutputCV
from climate_ref_esmvaltool.provenance import (
    CITATION_GLOBS,
    CLIMATE_DATA_DIR,
    ESMVALCORE,
    ESMVALTOOL,
    ESMVALTOOL_RUN,
    PROVENANCE_GLOBS,
    REFERENCE_DATA_DIR,
    import_esmvaltool_provenance,
    native_tracking_ids,
    read_esmvaltool_citations,
    read_esmvaltool_provenance,
    read_esmvaltool_versions,
    staged_file_table,
)
from climate_ref_esmvaltool.recipe import (
    _ESMVALCORE_COMMIT,
    _ESMVALTOOL_COMMIT,
    _RECIPES_REGISTRY_NAME,
    fix_annual_statistics_keep_year,
    load_recipe,
    prepare_climate_data,
    prepare_reference_data,
    recipe_hash,
    rewrite_mip_for_cmip7,
)
from climate_ref_esmvaltool.types import MetricBundleArgs, OutputBundleArgs, Recipe

_DATASETS_REGISTRY_NAME = "esmvaltool-datasets"


def registry_data_root() -> Path:
    """Return the root of the downloaded ESMValTool reference data.

    Every registry key is a DRS path below an ``ESMValTool`` directory,
    so the project anchors (``OBS``, ``OBS6``, ``native6``, ``obs4MIPs``) sit directly beneath this.
    """
    registry = dataset_registry_manager[_DATASETS_REGISTRY_NAME]
    return Path(registry.abspath) / "ESMValTool"  # type: ignore[attr-defined]


_STABLE_SESSION_NAME = "recipe"
"""Stable name for the ESMValTool session directory.

ESMValTool writes each run into a timestamped ``recipe_<YYYYMMDD>_<HHMMSS>`` session directory.
We rename it to this fixed name after the run so that the captured regression output is deterministic.
"""

_PROVENANCE_GLOB = "run/*/*/diagnostic_provenance.yml"
"""Glob (relative to the stabilised session directory) matching ESMValTool's per-run provenance YAML.

Single-sourced so the capture-side :attr:`ESMValToolDiagnostic.reconstruction_inputs` declaration and
the rebuild-side scan in :meth:`ESMValToolDiagnostic.build_execution_result` cannot drift apart.
"""


def get_cmip_source_type(
    input_files: dict[SourceDatasetType, pandas.DataFrame],
) -> SourceDatasetType:
    """Get the CMIP source type (CMIP6 or CMIP7) from input files."""
    if SourceDatasetType.CMIP7 in input_files:
        return SourceDatasetType.CMIP7
    return SourceDatasetType.CMIP6


def mask_fillvalues(array: np.ndarray) -> np.ma.MaskedArray:
    """Convert netCDF4 fill values in an array to a mask."""
    # Workaround for https://github.com/pydata/xarray/issues/2742
    defaults = {np.dtype(k): v for k, v in netCDF4.default_fillvals.items()}
    return np.ma.masked_equal(array, defaults[array.dtype])


def fillvalues_to_nan(array: np.ndarray) -> np.ndarray:
    """Convert netCDF4 fill values in an array to NaN."""
    return mask_fillvalues(array).filled(np.nan)


_DATASET_LABEL_COORD = "dataset"
"""Auxiliary coordinate holding the dataset label in ESMValTool's multi-dataset netCDF files."""


def index_dataset_labels(dataset: xr.Dataset) -> xr.Dataset:
    """Make the ``dataset`` label coordinate of an ESMValTool output file selectable.

    This decodes the labels and indexes them, so ``dataset.sel(dataset="<label>")`` works.
    Files without such a coordinate are returned unchanged.
    """
    if _DATASET_LABEL_COORD not in dataset.coords or dataset[_DATASET_LABEL_COORD].ndim != 1:
        return dataset
    labels = dataset[_DATASET_LABEL_COORD]
    decoded = [v.decode() if isinstance(v, bytes) else str(v) for v in labels.values.tolist()]
    dataset = dataset.assign_coords(
        {_DATASET_LABEL_COORD: (labels.dims, [v.strip() for v in decoded], labels.attrs)}
    )
    if _DATASET_LABEL_COORD not in dataset.dims:
        dataset = dataset.set_xindex(_DATASET_LABEL_COORD)
    return dataset


def series_values(dataset: xr.Dataset, name: str) -> xr.DataArray:
    """Get the values of a series from an ESMValTool output file.

    A multi-dataset file names its variable after its first dataset, which may be a reference
    with a different variable name, so a file holding a single variable falls back to that variable.
    """
    if name in dataset:
        return dataset[name]
    bounds = {dataset[coord].attrs.get("bounds") for coord in dataset.variables}
    candidates = [var for var in dataset.data_vars if var not in bounds and not str(var).endswith("_bnds")]
    if len(candidates) != 1:
        raise KeyError(f"No variable named {name!r} in file with variables {list(dataset.data_vars)}")
    return dataset[candidates[0]]


class ESMValToolDiagnostic(CommandLineDiagnostic):
    """ESMValTool Diagnostic base class."""

    base_recipe: ClassVar[str]

    provenance_tracks_outputs = False
    """ESMValTool's own PROV documents describe its outputs better than a scan of the output directory."""

    tool_packages = (ESMVALTOOL, ESMVALCORE)
    """ESMValTool and ESMValCore, whose versions, commits and dependencies the snapshot records."""

    reconstruction_inputs = (
        f"executions/{_STABLE_SESSION_NAME}/{_PROVENANCE_GLOB}",
        *(f"executions/{_STABLE_SESSION_NAME}/{glob}" for glob in PROVENANCE_GLOBS),
        *(f"executions/{_STABLE_SESSION_NAME}/{glob}" for glob in CITATION_GLOBS),
        STEP_LOG,
    )
    """Raw provenance that :meth:`build_execution_result` re-scans to rebuild the run's bundles.

    The provenance YAML lists the run's outputs,
    ESMValTool's PROV-XML documents and the REF's provenance step log make up the PROV document,
    and ESMValTool's BibTeX files hold the references that go into the citations.
    These files are not referenced by the CMEC output bundle, so the regression native set would not
    include them; declaring them here persists them into the baseline so a ``replay`` can rebuild the
    bundle. ``prepare_regression_output`` first stabilises the timestamped session directory to
    ``recipe`` and every path the provenance contains is then under the execution output directory, so
    the native sanitiser rewrites them to ``<OUTPUT_DIR>`` and the captured blobs stay portable.
    """

    @staticmethod
    @abstractmethod
    def update_recipe(
        recipe: Recipe,
        input_files: dict[SourceDatasetType, pandas.DataFrame],
    ) -> None:
        """
        Update the base recipe for the run.

        Parameters
        ----------
        recipe:
            The base recipe to update.
        input_files:
            The dataframe describing the input files.

        """

    def reduce_recipe_for_regression_fixture(
        self,
        recipe: Recipe,
        definition: ExecutionDefinition,
    ) -> None:
        """
        Optionally shrink the recipe for a regression-fixture run.

        Hook for diagnostics whose full recipe would produce a large committed regression bundle
        (e.g. many regions over a long timeseries).


        It is called for every execution,
        so the default should be a no-op
        and implementations should only apply changes when ``definition.key`` starts with ``"test-"``.

        Parameters
        ----------
        recipe:
            The recipe to update in place.
        definition:
            The execution definition; its ``key`` identifies regression-fixture runs.
        """

    @staticmethod
    def format_result(
        result_dir: Path,
        execution_dataset: ExecutionDatasetCollection,
        metric_args: MetricBundleArgs,
        output_args: OutputBundleArgs,
    ) -> tuple[CMECMetric, CMECOutput]:
        """
        Update the arguments needed to create a CMEC diagnostic and output bundle.

        Parameters
        ----------
        result_dir
            Directory containing executions from an ESMValTool run.
        execution_dataset
            The diagnostic dataset used for the diagnostic execution.
        metric_args
            Generic diagnostic bundle arguments.
        output_args
            Generic output bundle arguments.

        Returns
        -------
            The arguments needed to create a CMEC diagnostic and output bundle.
        """
        return CMECMetric.model_validate(metric_args), CMECOutput.model_validate(output_args)

    def prepare_regression_output(self, definition: ExecutionDefinition) -> None:
        """
        Stabilise the timestamped ESMValTool session directory for regression capture.

        Called only by the regression test-case runner (not during normal execution),
        so the timestamp rewriting never affects production runs.

        Parameters
        ----------
        definition
            A description of the information needed for this execution of the diagnostic
        """
        self._stabilise_execution_dir(definition)

    @staticmethod
    def _stabilise_execution_dir(definition: ExecutionDefinition) -> None:
        """
        Rename the timestamped ESMValTool session directory to a stable name.

        Rename the directory to :data:`_STABLE_SESSION_NAME`
        and rewrite the timestamped name embedded in the text outputs (provenance, ``index.html``, logs)
        so the paths they contain resolve to the renamed directory.

        Parameters
        ----------
        definition
            A description of the information needed for this execution of the diagnostic
        """
        executions_dir = definition.to_output_path("executions")
        session_dirs = sorted(path for path in executions_dir.glob("recipe_*") if path.is_dir())
        if not session_dirs:
            return

        session_dir = session_dirs[-1]
        old_name = session_dir.name
        stable_dir = executions_dir / _STABLE_SESSION_NAME
        if stable_dir.exists():
            shutil.rmtree(stable_dir)
        session_dir.rename(stable_dir)

        for pattern in ("*.json", "*.yml", "*.yaml", "*.txt", "*.html", "*.xml"):
            for file in stable_dir.rglob(pattern):
                content = file.read_text(encoding="utf-8")
                if old_name in content:
                    file.write_text(content.replace(old_name, _STABLE_SESSION_NAME), encoding="utf-8")

    def write_recipe(self, definition: ExecutionDefinition) -> Path:
        """
        Update the ESMValTool recipe for the diagnostic and write it to file.

        This is logged as the ``write-recipe`` provenance step,
        which used the base recipe from the recipes registry,
        and lists the edits that changed it.

        Parameters
        ----------
        definition
            A description of the information needed for this execution of the diagnostic

        Returns
        -------
        :
            The path to the written recipe.
        """
        with provenance_step(definition, "write-recipe", agent=provider_agent(self.provider)) as step:
            step.used.append(f"registry:{_RECIPES_REGISTRY_NAME}/{self.base_recipe}")
            digest = recipe_hash(self.base_recipe)
            if digest is not None:
                step.parameters["base_recipe_hash"] = digest

            input_files = {
                project: dataset_collection.datasets
                for project, dataset_collection in definition.datasets.items()
            }
            recipe = load_recipe(self.base_recipe)
            edits: list[tuple[str, Callable[[Recipe], object]]] = [
                (
                    f"{type(self).__name__}.update_recipe",
                    lambda recipe: self.update_recipe(recipe, input_files),
                ),
                (
                    f"{type(self).__name__}.reduce_recipe_for_regression_fixture",
                    lambda recipe: self.reduce_recipe_for_regression_fixture(recipe, definition),
                ),
                ("rewrite_mip_for_cmip7", rewrite_mip_for_cmip7),
                ("fix_annual_statistics_keep_year", fix_annual_statistics_keep_year),
            ]
            applied = []
            for name, edit in edits:
                before = copy.deepcopy(recipe)
                edit(recipe)
                if recipe != before:
                    applied.append(name)
            step.parameters["edits"] = ", ".join(applied)

            recipe_txt = yaml.safe_dump(recipe, sort_keys=False)
            logger.info(f"Using ESMValTool recipe:\n{recipe_txt}")
            recipe_path = definition.to_output_path("recipe.yml")
            with recipe_path.open("w", encoding="utf-8") as file:
                file.write(recipe_txt)
            step.generated.append(str(recipe_path))
        return recipe_path

    def tool_activity_name(self, definition: ExecutionDefinition, cmd: Sequence[str]) -> str | None:
        """
        Name ESMValTool's run of the recipe ``esmvaltool/run``.

        ESMValTool's own records of the run are renamed to the same activity on import
        (see [climate_ref_esmvaltool.provenance.ESMVALTOOL_RUN]).
        """
        return ESMVALTOOL_RUN

    def describe_run(self, definition: ExecutionDefinition, step: ActivityRecord) -> None:
        """
        Record the ESMValTool and ESMValCore that the run used on its ``esmvaltool/run`` tool activity.

        Both are installed from pinned git commits (see [climate_ref_esmvaltool.recipe]),
        which are recorded as the activity's
        [commits][climate_ref_core.provenance.ActivityRecord.commits].
        Their versions are those the run's log states
        ([read_esmvaltool_versions][climate_ref_esmvaltool.provenance.read_esmvaltool_versions]),
        or else those installed in the environment;
        a tool whose version neither states is left out of the activity's tools,
        and its commit is still recorded.

        Parameters
        ----------
        definition
            A description of the information needed for this execution of the diagnostic
        step
            The ``esmvaltool/run`` tool activity
        """
        sessions = sorted(path for path in definition.to_output_path("executions").glob("*") if path.is_dir())
        versions = read_esmvaltool_versions(sessions[-1]) if sessions else {}
        step.commits = {**step.commits, ESMVALTOOL: _ESMVALTOOL_COMMIT, ESMVALCORE: _ESMVALCORE_COMMIT}
        tools = {tool.partition("==")[0]: tool for tool in step.tools if "==" in tool}
        tools.update(
            {name: f"{name}=={versions[name]}" for name in (ESMVALTOOL, ESMVALCORE) if name in versions}
        )
        step.tools = list(tools.values())

    @staticmethod
    def _reference_data_root(definition: ExecutionDefinition) -> Path:
        """Return the directory ESMValCore should read OBS/OBS6/native6/obs4MIPs data from.

        A diagnostic that requested reference data gets a tree holding just its selection.
        One that did not gets the whole downloaded registry.
        """
        if SourceDatasetType.ESMValToolReference in definition.datasets:
            reference_data = definition.to_output_path(REFERENCE_DATA_DIR)
            prepare_reference_data(
                definition.datasets[SourceDatasetType.ESMValToolReference].datasets,
                reference_data_dir=reference_data,
            )
            return reference_data

        return registry_data_root()

    def build_cmd(self, definition: ExecutionDefinition) -> Iterable[str]:
        """
        Build the command to run an ESMValTool recipe.

        Parameters
        ----------
        definition
            A description of the information needed for this execution of the diagnostic

        Returns
        -------
        :
            The result of running the diagnostic.
        """
        recipe_path = self.write_recipe(definition)
        climate_data = definition.to_output_path(CLIMATE_DATA_DIR)

        # ESMValCore finds reference data from its own DRS templates,
        # so it gets its own rootpaths rather than sharing the instance_id tree that model data uses.
        # Staging only links the input files, so it is not a provenance step:
        # the provenance names each link by the file it points at (see _build_provenance).
        data_dir = self._reference_data_root(definition)

        for source_type, metric_dataset in definition.datasets.items():
            if source_type == SourceDatasetType.ESMValToolReference:
                continue
            prepare_climate_data(
                metric_dataset.datasets,
                climate_data_dir=climate_data,
            )

        _local_source = "esmvalcore.io.local.LocalDataSource"
        config: dict[str, Any] = {
            "output_dir": str(definition.to_output_path("executions")),
            "search_data": "quick",
            "projects": {
                "CMIP6": {
                    "data": {
                        "local": {
                            "type": _local_source,
                            "rootpath": str(climate_data),
                            "dirname_template": (
                                "{project}/{activity}/{institute}/{dataset}"
                                "/{exp}/{ensemble}/{mip}/{short_name}/{grid}/{version}"
                            ),
                            "filename_template": ("{short_name}_{mip}_{dataset}_{exp}_{ensemble}_{grid}*.nc"),
                        },
                    },
                },
                "CMIP7": {
                    "data": {
                        "local": {
                            "type": _local_source,
                            "rootpath": str(climate_data),
                            "dirname_template": (
                                "{project}/{activity}/{institute}/{dataset}"
                                "/{exp}/{ensemble}/{region}/{frequency}/{short_name}"
                                "/{branding_suffix}/{grid}/{version}"
                            ),
                            "filename_template": (
                                "{short_name}_{branding_suffix}_{frequency}_{region}"
                                "_{grid}_{dataset}_{exp}_{ensemble}*.nc"
                            ),
                        },
                    },
                },
                "obs4MIPs": {
                    "data": {
                        "local": {
                            "type": _local_source,
                            "rootpath": str(climate_data),
                            "dirname_template": "{project}/{dataset}/{version}",
                            "filename_template": "{short_name}_*.nc",
                        },
                    },
                },
            },
        }

        if not data_dir.exists():
            logger.warning(
                "ESMValTool observational and reanalysis data is not available "
                f"in {data_dir}, you may want to run the command "
                f"`ref datasets fetch-data --registry {_DATASETS_REGISTRY_NAME}`."
            )
        else:
            config["projects"]["OBS"] = {
                "data": {
                    "local": {
                        "type": _local_source,
                        "rootpath": str(data_dir / "OBS"),
                        "dirname_template": "Tier{tier}/{dataset}",
                        "filename_template": (
                            "{project}_{dataset}_{type}_{version}_{mip}_{short_name}[_.]*nc"
                        ),
                    },
                },
            }
            config["projects"]["OBS6"] = {
                "data": {
                    "local": {
                        "type": _local_source,
                        "rootpath": str(data_dir / "OBS"),
                        "dirname_template": "Tier{tier}/{dataset}",
                        "filename_template": (
                            "{project}_{dataset}_{type}_{version}_{mip}_{short_name}[_.]*nc"
                        ),
                    },
                },
            }
            config["projects"]["native6"] = {
                "data": {
                    "local": {
                        "type": _local_source,
                        "rootpath": str(data_dir / "native6"),
                        "dirname_template": "Tier{tier}/{dataset}/{version}/{frequency}/{short_name}",
                        "filename_template": "*.nc",
                    },
                },
            }
            config["projects"]["obs4MIPs"]["data"]["esmvaltool"] = {
                "type": _local_source,
                "rootpath": str(data_dir),
                "dirname_template": "{project}/{dataset}/{version}",
                "filename_template": "{short_name}_*.nc",
            }

        config_dir = definition.to_output_path("config")
        config_dir.mkdir(exist_ok=True)
        config_txt = yaml.safe_dump(config)
        logger.info(f"Using ESMValTool configuration:\n{config_txt}")
        with (config_dir / "config.yml").open("w", encoding="utf-8") as file:
            file.write(config_txt)

        return [
            "esmvaltool",
            "run",
            f"--config-dir={config_dir}",
            f"{recipe_path}",
        ]

    def build_execution_result(
        self,
        definition: ExecutionDefinition,
    ) -> ExecutionResult:
        """
        Build the diagnostic result after running an ESMValTool recipe.

        Parameters
        ----------
        definition
            A description of the information needed for this execution of the diagnostic

        Returns
        -------
        :
            The resulting diagnostic.
        """
        executions_dir = definition.to_output_path("executions")
        stable_dir = executions_dir / _STABLE_SESSION_NAME
        # Prefer the stabilised directory; fall back to the timestamped directory
        # for regression baselines generated before stabilisation was introduced.
        result_dir = stable_dir if stable_dir.exists() else max(executions_dir.glob("*"))

        metric_args = CMECMetric.create_template()
        output_args = CMECOutput.create_template()

        # Input selectors for the datasets used in the diagnostic.
        if SourceDatasetType.CMIP6 in definition.datasets:
            input_selectors = definition.datasets[SourceDatasetType.CMIP6].selector_dict()
        elif SourceDatasetType.CMIP7 in definition.datasets:
            input_selectors = definition.datasets[SourceDatasetType.CMIP7].selector_dict()
        elif SourceDatasetType.obs4MIPs in definition.datasets:
            input_selectors = definition.datasets[SourceDatasetType.obs4MIPs].selector_dict()
        else:
            input_selectors = {}

        # Add the plots and data files, and the series extracted from each file
        series_by_file: dict[str, list[SeriesMetricValue]] = {}
        plot_suffixes = {".png", ".jpg", ".pdf", ".ps"}
        # Sort metadata files for stable processing
        metadata_files = sorted(result_dir.glob(_PROVENANCE_GLOB))
        for metadata_file in metadata_files:
            metadata = yaml.safe_load(metadata_file.read_text(encoding="utf-8"))
            for filename in metadata:
                caption = metadata[filename].get("caption", "")
                relative_path = definition.as_relative_path(filename)
                for file_def in (*definition.diagnostic.files, *definition.diagnostic.series):
                    if fnmatch.fnmatch(
                        str(relative_path),
                        f"executions/*/{file_def.file_pattern.format(**input_selectors)}",
                    ):
                        dimensions = file_def.dimensions
                        break
                else:
                    dimensions = {}
                if relative_path.suffix in plot_suffixes:
                    key = OutputCV.PLOTS.value
                else:
                    key = OutputCV.DATA.value
                output_args[key][f"{relative_path}"] = {
                    OutputCV.FILENAME.value: f"{relative_path}",
                    OutputCV.LONG_NAME.value: caption,
                    OutputCV.DESCRIPTION.value: "",
                    OutputCV.DIMENSIONS.value: dimensions,
                }
                series_by_file.setdefault(str(relative_path), []).extend(
                    self._extract_series_from_file(
                        definition,
                        filename,
                        relative_path,
                        caption=caption,
                        input_selectors=input_selectors,
                    )
                )

        # Add the index.html file
        index_html = str(definition.as_relative_path(result_dir / "index.html"))
        output_args[OutputCV.HTML.value][index_html] = {
            OutputCV.FILENAME.value: index_html,
            OutputCV.LONG_NAME.value: "Results page",
            OutputCV.DESCRIPTION.value: "Page showing the executions of the ESMValTool run.",
        }
        output_args[OutputCV.INDEX.value] = index_html

        # Add the (debug) log file
        output_args[OutputCV.PROVENANCE.value][OutputCV.LOG.value] = str(
            definition.as_relative_path(result_dir / "run" / "main_log_debug.txt")
        )

        # Update the diagnostic and output bundle with diagnostic specific executions.
        metric_bundle, output_bundle = self.format_result(
            result_dir=result_dir,
            execution_dataset=definition.datasets,
            metric_args=metric_args,
            output_args=output_args,
        )

        # Add the extra information from the groupby operations
        if len(metric_bundle.DIMENSIONS[MetricCV.JSON_STRUCTURE.value]):
            metric_bundle = metric_bundle.prepend_dimensions(input_selectors)

        return ExecutionResult.build_from_output_bundle(
            definition,
            cmec_output_bundle=output_bundle,
            cmec_metric_bundle=metric_bundle,
            series=[value for values in series_by_file.values() for value in values],
            provenance=self._build_provenance(
                definition,
                result_dir,
                output_bundle,
                series_sources=[filename for filename, values in series_by_file.items() if values],
            ),
            citations=self._read_citations(result_dir),
        )

    @staticmethod
    def _read_citations(result_dir: Path) -> list[CitationEntry]:
        """
        Read the references ESMValTool reports (see [climate_ref_esmvaltool.provenance]).

        A failure is logged, and the execution is cited without them.
        """
        try:
            return read_esmvaltool_citations(result_dir)
        except Exception:
            logger.exception(f"Could not read the ESMValTool citations in {result_dir}")
            return []

    def _build_provenance(
        self,
        definition: ExecutionDefinition,
        result_dir: Path,
        output_bundle: CMECOutput,
        series_sources: Iterable[str],
    ) -> ExecutionProvenance | None:
        """
        Build the execution's provenance, with ESMValTool's own records.

        The document holds the steps in the step log,
        ESMValTool's PROV documents (see [climate_ref_esmvaltool.provenance]),
        in which each staged input is renamed to the input file it links to
        ([staged_file_table][climate_ref_esmvaltool.provenance.staged_file_table]),
        and a ``build-result`` step that used every output the bundle names
        and derives the series bundle from the files the series were extracted from.
        Input files whose dataset row has no ``tracking_id`` take the one ESMValTool recorded
        ([native_tracking_ids][climate_ref_esmvaltool.provenance.native_tracking_ids]).

        Parameters
        ----------
        definition
            A description of the information needed for this execution of the diagnostic
        result_dir
            The ESMValTool session directory
        output_bundle
            The output bundle
        series_sources
            Files series were extracted from, relative to the output directory

        Returns
        -------
        :
            The provenance, or None if it could not be built,
            so that the default document is written and the execution does not fail
        """
        try:
            agent = provider_agent(self.provider)
            # Read first, so that the input files' identifiers can use the tracking ids ESMValTool recorded
            native = read_esmvaltool_provenance(result_dir)
            staged = staged_file_table(definition, native)
            tracking_ids = native_tracking_ids(definition, native, staged) if native is not None else None
            provenance = ExecutionProvenance(definition, tracking_ids=tracking_ids)
            # Older step logs hold a "stage-inputs" step, whose derivations would say the links are new data
            provenance.add_logged_steps(skip={"stage-inputs"})
            if native is None:
                logger.info(f"No ESMValTool provenance documents found in {result_dir}")
            else:
                import_esmvaltool_provenance(provenance, native, staged, session_dir=result_dir)

            outputs = [
                info.filename
                for attr in ("plots", "data", "html")
                for info in (getattr(output_bundle, attr) or {}).values()
            ]
            step = ProvenanceStep(
                name=provenance.build_step,
                agent=agent,
                produces_data=False,
                used=list(dict.fromkeys(outputs)),
                generated=["output.json", "diagnostic.json"],
                derivations=[("series.json", source) for source in dict.fromkeys(series_sources)],
            )
            step.ended = step.started
            provenance.add_step(step)
        except Exception:
            logger.exception(
                f"Could not build the ESMValTool provenance in {definition.output_directory}, "
                "writing the default document instead"
            )
            return None
        return provenance

    def _extract_series_from_file(
        self,
        definition: ExecutionDefinition,
        filename: Path,
        relative_path: Path,
        caption: str,
        input_selectors: dict[str, str],
    ) -> list[SeriesMetricValue]:
        """
        Extract series data from a file if it matches any of the series definitions.

        String values in :attr:`SeriesDefinition.sel` are formatted with ``input_selectors``,
        so a definition can select the model by its label, e.g. ``{"dataset": "{source_id}"}``.
        """
        variable_attributes = (
            "long_name",
            "standard_name",
            "units",
        )

        series = []
        for series_def in definition.diagnostic.series:
            if fnmatch.fnmatch(
                str(relative_path),
                f"executions/*/{series_def.file_pattern.format(**input_selectors)}",
            ):
                dataset = xr.open_dataset(filename, decode_times=xr.coders.CFDatetimeCoder(use_cftime=True))
                dataset = index_dataset_labels(dataset)
                sel = {
                    key: value.format(**input_selectors) if isinstance(value, str) else value
                    for key, value in (series_def.sel or {}).items()
                }
                try:
                    dataset = dataset.sel(sel)
                except KeyError as exc:
                    labels = (
                        dataset[_DATASET_LABEL_COORD].values.tolist()
                        if _DATASET_LABEL_COORD in dataset.coords
                        else None
                    )
                    msg = f"No data matching {sel} in {filename} (dataset labels: {labels})"
                    raise KeyError(msg) from exc
                attributes = {
                    attr: dataset.attrs[attr] for attr in series_def.attributes if attr in dataset.attrs
                }
                attributes["caption"] = caption
                attributes["values_name"] = series_def.values_name
                attributes["index_name"] = series_def.index_name
                values = series_values(dataset, series_def.values_name)
                for attr in variable_attributes:
                    if attr in values.attrs:
                        attributes[f"value_{attr}"] = values.attrs[attr]
                    if attr in dataset[series_def.index_name].attrs:
                        attributes[f"index_{attr}"] = dataset[series_def.index_name].attrs[attr]
                # TODO: Handle masked values in the index
                index = dataset[series_def.index_name].values.tolist()
                if hasattr(index[0], "calendar"):
                    attributes["calendar"] = index[0].calendar
                if hasattr(index[0], "isoformat"):
                    # Convert time objects to strings.
                    index = [v.isoformat() for v in index]
                elif isinstance(index[0], bytes):
                    # Convert byte strings from NetCDF to regular strings.
                    index = [v.decode().strip() for v in index]

                # A reference (observation) series is signalled by ``reference_source_id`` in the
                # definition's dimensions; everything else is a model series.
                kind: MetricValueKind = (
                    "reference" if "reference_source_id" in series_def.dimensions else "model"
                )
                series.append(
                    SeriesMetricValue(
                        dimensions={**input_selectors, **series_def.dimensions},
                        kind=kind,
                        values=fillvalues_to_nan(values.values).tolist(),
                        index=index,
                        index_name=series_def.index_name,
                        attributes=attributes,
                    )
                )
        return series
