# package marker

# The one place the running service reads its version from. The api project is
# not installed as a package, so there is no metadata to read at runtime.
# tests/test_version.py fails when this disagrees with api/pyproject.toml,
# package.json or CITATION.cff.
__version__ = "0.3.2"
