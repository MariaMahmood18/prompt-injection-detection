"""Test-only shim: if pyarrow is unavailable, store 'parquet' files as pickles."""
import pandas as pd

try:
    import pyarrow  # noqa: F401
except ImportError:  # pragma: no cover - only in minimal sandboxes
    def _to_parquet(self, path, *a, **k):
        self.to_pickle(str(path))

    def _read_parquet(path, *a, **k):
        return pd.read_pickle(str(path))

    pd.DataFrame.to_parquet = _to_parquet
    pd.read_parquet = _read_parquet
