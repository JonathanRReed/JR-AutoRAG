# The one place the running service reads its version from. The container image
# runs the api project without installing it, so there may be no metadata to read.
# tests/test_version.py fails when this disagrees with api/pyproject.toml,
# package.json or CITATION.cff.
__version__ = "0.3.2"
