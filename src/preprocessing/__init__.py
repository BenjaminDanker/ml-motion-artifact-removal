"""SNIRF conversion, resting-run alignment, and HbO caching."""

from third_party_setup import configure_pysnirf2_logging

# Must run before cedalion (and its SNIRF reader) is first imported.
configure_pysnirf2_logging()
