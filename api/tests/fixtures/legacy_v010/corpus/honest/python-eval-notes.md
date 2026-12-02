# Parsing settings safely

Do not call eval() on settings read from disk. Use ast.literal_eval(raw) for Python literals:

    import ast
    value = ast.literal_eval(raw)

The calculator plugin still uses eval("2 + 2") in its own tests, and the loader runs exec(code, namespace) on trusted files only.

Older scripts shell out with os.system("ls -la") and load modules with __import__("json"). Both should be replaced.
