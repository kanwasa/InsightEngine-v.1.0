from insight_engine.session import Sessiondata

session = Sessiondata("src/sample.csv")

raw = session.get_raw_df()
working = session.get_working_df()

print(raw.head())

print(raw is working)
print(raw.equals(working))


session.reset()