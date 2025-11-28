"""SQLite database tool for schema introspection and query execution.

This module provides a simple interface for interacting with SQLite databases,
including listing tables, inspecting schemas, and executing SQL queries.
"""

from __future__ import annotations
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


@dataclass
class SQLResult:
    """Result of a SQL query execution."""

    sql: str
    columns: List[str]
    rows: List[Tuple[Any, ...]]
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert result to dictionary format."""
        return {
            "sql": self.sql,
            "columns": self.columns,
            "rows": [list(row) for row in self.rows],
            "error": self.error,
        }


class SQLiteTool:
    """Tool for SQLite database operations: schema introspection and query execution."""

    def __init__(self, db_path: str | Path) -> None:
        """Initialize SQLite tool.
        
        Args:
            db_path: Path to SQLite database file.
        """
        self.db_path = Path(db_path)
        if not self.db_path.exists():
            raise FileNotFoundError(f"SQLite DB not found at {self.db_path}")

    def _connect(self) -> sqlite3.Connection:
        """Create a database connection with row factory."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def list_tables(self) -> List[str]:
        """List all tables and views in the database."""
        with self._connect() as conn:
            cur = conn.execute(
                "SELECT name FROM sqlite_master WHERE type IN ('table','view') ORDER BY name"
            )
            return [row[0] for row in cur.fetchall()]

    def get_table_info(self, table: str) -> List[Dict[str, Any]]:
        """Get column information for a table.
        
        Args:
            table: Table name (handles quoted names like "Order Details").
        
        Returns:
            List of column dictionaries with name, type, and other metadata.
        """
        with self._connect() as conn:
            clean_table = table.strip('"').strip("'")
            quoted_table = f'"{clean_table}"'
            cur = conn.execute(f"PRAGMA table_info({quoted_table})")
            return [dict(row) for row in cur.fetchall()]

    def describe_schema(self) -> str:
        """Generate a human-readable schema summary.
        
        Returns:
            Multi-line string describing all tables and their columns.
        """
        lines: List[str] = []
        for table in self.list_tables():
            cols = self.get_table_info(table)
            fields = ", ".join(f"{c['name']}({c['type']})" for c in cols)
            lines.append(f"{table}: {fields}")
        return "\n".join(lines)

    def schema_payload(self) -> Dict[str, Any]:
        """Get full schema as a nested dictionary.
        
        Returns:
            Dictionary mapping table names to their column information.
        """
        payload = {}
        for table in self.list_tables():
            payload[table] = self.get_table_info(table)
        return payload

    def run_sql(self, sql: str, params: Sequence[Any] | None = None) -> SQLResult:
        """Execute a SQL query and return results.
        
        Args:
            sql: SQL query string.
            params: Optional query parameters for parameterized queries.
        
        Returns:
            SQLResult with columns, rows, and optional error message.
        """
        params = params or []
        try:
            with self._connect() as conn:
                cur = conn.execute(sql, params)
                rows = cur.fetchall()
                result = SQLResult(
                    sql=sql,
                    columns=[col[0] for col in cur.description] if cur.description else [],
                    rows=[tuple(row) for row in rows],
                )
        except Exception as exc:
            result = SQLResult(sql=sql, columns=[], rows=[], error=str(exc))
        return result

    def explain(self, sql: str) -> SQLResult:
        """Get query execution plan for a SQL query.
        
        Args:
            sql: SQL query string.
        
        Returns:
            SQLResult containing the EXPLAIN QUERY PLAN output.
        """
        plan_sql = f"EXPLAIN QUERY PLAN {sql}"
        return self.run_sql(plan_sql)
