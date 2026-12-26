from sqlalchemy.engine import make_url

from databricks.sqlalchemy import DatabricksDialect


def test_explicit_url_port():
    url = make_url("databricks://token:abc@example.com:8443?http_path=/sql/test")
    _, kwargs = DatabricksDialect().create_connect_args(url)
    assert kwargs["server_hostname"] == "example.com"
    assert kwargs["_port"] == 8443


def test_unspecified_url_port():
    url = make_url("databricks://token:abc@example.com?http_path=/sql/test")
    _, kwargs = DatabricksDialect().create_connect_args(url)
    assert "_port" not in kwargs
