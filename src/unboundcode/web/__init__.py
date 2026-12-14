"""UnboundCode Web Dashboard package."""


def create_app(*, dev: bool = False):
    """Create the FastAPI application (lazy import)."""
    from unboundcode.web.server import create_app as _create_app
    return _create_app(dev=dev)


__all__ = ["create_app"]
