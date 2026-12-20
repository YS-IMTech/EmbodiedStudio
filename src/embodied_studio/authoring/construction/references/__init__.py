"""Construction guidance with versioned metadata; reading never executes native tools."""

from embodied_studio.authoring.construction.references.catalog import CatalogError, ReferenceCatalog
from embodied_studio.resources.paths import resource_root

DEFAULT_LIBRARY = resource_root() / "construction_library"
