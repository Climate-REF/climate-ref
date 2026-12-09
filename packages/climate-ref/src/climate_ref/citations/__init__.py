"""
Citations of the data, software and methods behind REF results.

Citations are recorded without network access and looked up later:

- When a dataset is ingested, its citation keys are computed from its metadata
  ([climate_ref.citations.keys]) and stored as unresolved citations linked to the dataset
  ([climate_ref.citations.store.safely_link_dataset_citations]),
  with the DOI that reference data files give for their citation, if any.
- When an execution's result is ingested, the entries of its ``citations.bib``
  (see [climate_ref_core.citations]) are stored and linked to the execution
  ([climate_ref.citations.store.ingest_execution_citations]).
- ``ref citations resolve`` looks up every unresolved citation in the services that know it,
  such as the CMIP7 citation service, the CMIP6 citation service at DKRZ and doi.org
  ([climate_ref.citations.resolve]),
  and the handles of CMIP6 and CMIP7 datasets in the Handle service ([climate_ref.citations.handles]).

Read the citations of executions and charts with ``Reader(db).citations``
([climate_ref.results.citations.CitationsReader]).
"""
