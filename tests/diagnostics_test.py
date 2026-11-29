import json

from insight_engine.session import Sessiondata
from insight_engine.data.diagnostics import DataDiagnostics


session = Sessiondata("src/sample.csv")

diagnostics = DataDiagnostics(
    session.get_working_df()
)

report = diagnostics.get_report()

print(json.dumps(report, indent=4, allow_nan=False))