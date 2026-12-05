"""SDK SQL assembly over the actual shared core transaction rules."""

from collections.abc import Callable

from vv_agent.kernel._reducer import Fold as CoreFold
from vv_agent.kernel._sql import LedgerIntegrityError, UnsupportedFeatureLevel
from vv_agent.kernel._sql import SQLSessionTx as SQLSessionTx
from vv_agent.kernel._sql import SQLStore as CoreSQLStore

from .reducer import Fold


class SQLStore(CoreSQLStore):
    # Concrete driver constructors own connections and need not call super().
    _fold_factory: Callable[[], CoreFold] = Fold

    def __init__(self, *, fold_factory: Callable[[], CoreFold] = Fold):
        super().__init__(fold_factory=fold_factory)

    def enable_w3_writes(self) -> None:
        """Explicitly raise an installed S1 store's write ceiling to at least 3 as its owner."""
        if self._root_store is not None or getattr(self, "runtime_mode", "unbound-internal") != "unbound-internal":
            raise ValueError("W3 write activation requires the database owner store")
        with self._transaction():
            rows = self._rows(f"SELECT storage_major,write_level FROM sk_settings WHERE singleton=1{self.lock_clause}")
            if len(rows) != 1 or rows[0][0] != "S1":
                raise LedgerIntegrityError("settings do not identify an S1 store")
            level = rows[0][1]
            if type(level) is not int or level not in (1, 2, 3, 4):
                raise UnsupportedFeatureLevel("unsupported database write level")
            if level < 3:
                self._rows("UPDATE sk_settings SET write_level=3 WHERE singleton=1")
