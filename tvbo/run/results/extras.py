"""What a backend left beside the fields a result declares."""


class Extras:
    """Whatever else a backend returned (`_extras`), read as attributes of the result."""

    _extras: dict

    def __getattr__(self, name):
        if not name.startswith("_") and name in self._extras:
            return self._extras[name]
        raise AttributeError(f"{type(self).__name__} has no attribute {name!r}")
