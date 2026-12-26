from datetime import time, timezone

from databricks.sqlalchemy._types import DatabricksTimeType


def test_native_time_result():
    value = time(12, 34, 56, 123456, tzinfo=timezone.utc)
    assert DatabricksTimeType().process_result_value(value, None) is value


def test_string_and_null_time_results():
    processor = DatabricksTimeType()
    assert processor.process_result_value("00:00:00.000001", None) == time(0, 0, 0, 1)
    assert processor.process_result_value(None, None) is None
