from insight_engine.session import Sessiondata
from insight_engine.config import LLMConfig
from insight_engine.data.context import DataContext
from insight_engine.analysis.ollama_client import OllamaClient
from insight_engine.guardrails.validator import PlanValidator


session = Sessiondata("src/sample.csv")

df = session.get_working_df()

context = DataContext(df)

dataset_context = context.build_context(
    include_sample=False
)

config = LLMConfig(
    model="qwen3.5:4b"
)

llm = OllamaClient(config)

validator = PlanValidator()

request = """
Fill missing age values using the median.
Fill missing salary values using the mean.
Remove duplicate rows.
"""

print("Generating execution plan...\n")

plan = llm.generate_plan(
    user_request=request,
    dataset_context=dataset_context
)

print(plan.model_dump_json(indent=4))

validator.validate(plan, df)

print("\nPlan validation passed")

print(
    "Requires approval:",
    validator.requires_approval(plan)
)

assert session.get_raw_df().equals(
    session.get_working_df()
)

print("Dataset remains unchanged")
print("\nOllama integration test passed")