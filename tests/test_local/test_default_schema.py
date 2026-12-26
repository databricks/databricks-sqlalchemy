from unittest.mock import Mock

from sqlalchemy.engine import make_url

from databricks.sqlalchemy import DatabricksDialect


def test_initialize_preserves_configured_schema():
    dialect = DatabricksDialect()
    dialect.create_connect_args(make_url("databricks://example.com?schema=analytics"))
    dialect.initialize(Mock())
    assert dialect.default_schema_name == "analytics"
