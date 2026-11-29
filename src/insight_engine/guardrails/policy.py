class GuardrailPolicy:

    ALLOWED_OPERATIONS = frozenset({
        "drop_duplicates",
        "drop_missing",
        "fill_missing",
        "drop_column",
        "rename_column",
        "convert_dtype"
    })

    DESTRUCTIVE_OPERATIONS = frozenset({
        "drop_duplicates",
        "drop_missing",
        "drop_column"
    })

    ALLOWED_FILL_STRATEGIES = frozenset({
        "mean",
        "median",
        "mode",
        "constant"
    })

    ALLOWED_DTYPES = frozenset({
        "int64",
        "Int64",
        "float64",
        "string",
        "category"
    })

    REQUIRED_PARAMETERS = {
        "drop_duplicates": set(),
        "drop_missing": {"column"},
        "fill_missing": {"column", "strategy"},
        "drop_column": {"column"},
        "rename_column": {"column", "new_name"},
        "convert_dtype": {"column", "dtype"}
    }

    OPTIONAL_PARAMETERS = {
        "fill_missing": {"value"}
    }

    MAX_OPERATIONS = 20

    def requires_approval(
        self,
        operation: str
    ) -> bool:

        return operation in self.DESTRUCTIVE_OPERATIONS