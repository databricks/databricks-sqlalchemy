from unittest.mock import Mock

import pytest

from databricks.sqlalchemy import DatabricksDialect


@pytest.mark.parametrize(
    "table, quoted", [("sales`west", "`sales``west`"), ("sales%2026", "`sales%2026`")]
)
def test_describe_quotes_table_name(table, quoted):
    dialect = DatabricksDialect()
    connection = Mock()
    dialect._describe_table_extended(
        connection,
        table,
        catalog_name="main",
        schema_name="reports",
        expect_result=False,
    )

    stmt = connection.execute.call_args.args[0]
    assert str(stmt.compile(dialect=dialect)) == (
        f"DESCRIBE TABLE EXTENDED `main`.`reports`.{quoted}"
    )


def test_show_tables_and_views_quote_each_identifier():
    dialect = DatabricksDialect()
    dialect.catalog = "my`catalog"
    connection = Mock()
    connection.execute.return_value.all.return_value = []

    dialect.get_table_names(connection, schema="sales%west")

    assert [
        str(call.args[0].compile(dialect=dialect))
        for call in connection.execute.call_args_list
    ] == [
        "SHOW TABLES FROM `my``catalog`.`sales%west`",
        "SHOW VIEWS FROM `my``catalog`.`sales%west`",
    ]
