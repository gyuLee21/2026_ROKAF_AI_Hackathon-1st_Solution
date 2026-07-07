import ast
from pathlib import Path


def test_run_mission_does_not_import_training_pipeline():
    source = Path("bda_pipeline/app/run_mission.py").read_text(encoding="utf-8-sig")
    tree = ast.parse(source)

    imported_modules: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_modules.append(node.module)

    assert "bda_pipeline.training" not in imported_modules
    assert "bda_pipeline.app.train_models" not in imported_modules
    assert not any(module.startswith("bda_pipeline.training.") for module in imported_modules)
