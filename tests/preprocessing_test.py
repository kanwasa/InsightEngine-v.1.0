from insight_engine.session import Sessiondata
from insight_engine.data.preprocessing import DataPreprocessor
from insight_engine.data.diagnostics import DataDiagnostics

session = Sessiondata("src/sample.csv")

preprocessor = DataPreprocessor(
    session.get_working_df()
)

print("Before preprocessing:")
print(session.get_working_df())

preprocessor.fill_missing("age", "mean")
preprocessor.fill_missing("salary", "median")
preprocessor.drop_duplicates()

session.update_working_df(
    preprocessor.get_dataframe()
)

print("\nAfter preprocessing:")
print(session.get_working_df())

diagnostics = DataDiagnostics(
    session.get_working_df()
)

print("\nMissing values:")
print(diagnostics.get_missing_values())

print("\nOriginal dataset preserved:")
print(session.get_raw_df())

session.reset()

assert session.get_raw_df().equals(
    session.get_working_df()
)

print("\nReset test passed")