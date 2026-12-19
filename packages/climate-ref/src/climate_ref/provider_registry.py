"""
Registry of the currently active providers in the REF

This module provides a registry for the currently active providers.
Often, we can't directly import a provider and it's diagnostics
as each provider maintains its own virtual environment to avoid dependency conflicts.

For remote providers, a proxy is used to access the metadata associated with the diagnostics.
These diagnostics cannot be run locally, but can be executed using other executors.
"""

from attrs import field, frozen
from loguru import logger
from sqlalchemy import insert, select
from sqlalchemy.exc import IntegrityError

from climate_ref.config import Config
from climate_ref.database import Database
from climate_ref.models import Diagnostic as DiagnosticModel
from climate_ref.models import Provider as ProviderModel
from climate_ref_core.diagnostics import Diagnostic
from climate_ref_core.providers import DiagnosticProvider, import_provider


def _register_provider(db: Database, provider: DiagnosticProvider) -> None:
    """
    Register a provider with the database

    This is temporary until we have a proper flow for registering providers

    Parameters
    ----------
    provider
        DiagnosticProvider instance
    """
    provider_model, created = db.get_or_create(
        ProviderModel,
        slug=provider.slug,
        defaults={
            "name": provider.name,
            # TODO: Handle if this changes
            "version": provider.version,
        },
    )
    if created:
        logger.info(f"Created provider {provider.slug}")
        db.session.flush()

    existing = set(
        db.session.scalars(
            select(DiagnosticModel.slug).where(DiagnosticModel.provider_id == provider_model.id)
        )
    )
    missing = [
        {"slug": diagnostic.slug, "provider_id": provider_model.id, "name": diagnostic.name}
        for diagnostic in provider.diagnostics()
        if diagnostic.slug not in existing
    ]
    if not missing:
        return

    # One savepoint for the whole provider.
    # If another writer registered a diagnostic concurrently,
    # retry individually to distinguish genuine errors.
    try:
        with db.session.begin_nested():
            db.session.execute(insert(DiagnosticModel), missing)
    except IntegrityError:
        for row in missing:
            _, created = db.get_or_create(
                DiagnosticModel,
                slug=row["slug"],
                provider_id=row["provider_id"],
                defaults={"name": row["name"]},
            )
            if created:
                logger.info(f"Created diagnostic {provider.slug}/{row['slug']}")
    else:
        for row in missing:
            logger.info(f"Created diagnostic {provider.slug}/{row['slug']}")


@frozen
class ProviderRegistry:
    """
    Registry for the currently active providers

    In some cases we can't directly import a provider and it's diagnostics,
    in this case we need to proxy the diagnostics.
    """

    providers: list[DiagnosticProvider] = field(factory=list)

    def get(self, slug: str) -> DiagnosticProvider:
        """
        Retrieve a provider by name

        Parameters
        ----------
        slug
            Slug of the provider of interest

        Raises
        ------
        KeyError
            A provider with the matching slug has not been registered

        Returns
        -------
            The requested provider
        """
        for p in self.providers:
            if p.slug == slug:
                return p

        raise KeyError(f"No provider with slug matching: {slug}")

    def get_metric(self, provider_slug: str, diagnostic_slug: str) -> "Diagnostic":
        """
        Retrieve a diagnostic by name

        This is a convenience method to retrieve a diagnostic from a provider

        Parameters
        ----------
        provider_slug :
            Slug of the provider of interest
        diagnostic_slug
            Slug of the diagnostic of interest

        Raises
        ------
        KeyError
            If the provider/diagnostic with the given slugs is not found.

        Returns
        -------
            The requested diagnostic.
        """
        return self.get(provider_slug).get(diagnostic_slug)

    @staticmethod
    def build_from_config(
        config: Config,
        db: Database | None = None,
        *,
        configure: bool = True,
        register: bool = True,
    ) -> "ProviderRegistry":
        """
        Discover configured providers and optionally register them in the database.

        Parameters
        ----------
        config
            Configuration object.
        db
            Required only when registering providers.
        configure
            Whether to call each provider's ``configure`` hook.
            Metadata-only commands can disable this to avoid setup side effects such as conda bootstrap.
        register
            Whether to upsert provider and diagnostic rows into the database.

            Registration is the only step here that writes to the database.
            Read-only consumers (e.g. the API serving a database mounted read-only)
            must set this to ``False``; the provider and diagnostic rows they need
            are written by the CLI (``ref providers setup``) and the workers.

        Returns
        -------
        :
            A new ProviderRegistry instance.
        """
        providers = []
        for provider_info in config.diagnostic_providers:
            provider = import_provider(provider_info.provider)
            if configure:
                provider.configure(config)
            providers.append(provider)

        if register:
            if db is None:
                raise ValueError("Provider registration requires a database")
            with db.session.begin():
                for provider in providers:
                    _register_provider(db, provider)

        return ProviderRegistry(providers=providers)
