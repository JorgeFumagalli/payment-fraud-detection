"""Public checkout safety and README local-link checks.

This is a guard against accidental versioning of known private payment data,
not a comprehensive secret scan or a legal clearance of dataset provenance.
"""
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
ALLOWED_CSV = {"results/audited_model_comparison.csv"}
SENSITIVE_EXTENSIONS = {".parquet", ".xlsx", ".xls", ".pt", ".pth", ".pkl", ".joblib", ".db", ".sqlite"}


def _tracked():
    completed = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        check=True,
    )
    return [Path(x.decode("utf-8")) for x in completed.stdout.split(b"\0") if x]


def test_no_private_transaction_files_are_tracked():
    names = {path.as_posix() for path in _tracked()}
    assert not any(
        part.startswith("df1") or part.startswith("test_predictions")
        or part in {"processed_data", "models"}
        or path.startswith(("artifacts/processed/", "data/raw/", "data/processed/"))
        for path in names if not path.endswith("/.gitkeep")
        for part in [path.rsplit("/", 1)[-1]]
    )
    assert not any(Path(name).suffix.lower() in SENSITIVE_EXTENSIONS for name in names)
    assert {name for name in names if name.endswith(".csv")} <= ALLOWED_CSV


def test_tracked_aggregate_csv_has_no_transaction_identifiers():
    path = ROOT / "results" / "audited_model_comparison.csv"
    assert path.is_file()
    header = path.read_text(encoding="utf-8").splitlines()[0].lower().split(",")
    assert not {"transaction_id", "card_number", "user_id", "device_id", "merchant_id"} & set(header)
    # Seven models, one aggregate record per model; no transaction rows.
    assert len(path.read_text(encoding="utf-8").splitlines()) == 8


def test_readme_internal_links_exist():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for path in re.findall(r"\]\(([^)]+)\)", readme):
        if path.startswith(("https://", "http://", "#", "mailto:")):
            continue
        target = path.split("#", 1)[0]
        if target:
            assert (ROOT / target).exists(), f"Broken internal README link: {path}"


def test_case_organization_name_is_not_in_public_files():
    # Deliberately assemble the retired name so this safeguard does not
    # itself add that name to any published source text.
    forbidden_pattern = r"cloud[\\s_-]*walk"
    for item in _tracked():
        if item.suffix.lower() not in {".md", ".txt", ".py", ".json", ".yml", ".yaml", ".toml", ".ini"}:
            continue
        text = (ROOT / item).read_text(encoding="utf-8", errors="replace")
        assert not re.search(forbidden_pattern, item.as_posix(), re.IGNORECASE)
        assert not re.search(forbidden_pattern, text, re.IGNORECASE), (
            f"Organization reference in {item.as_posix()}"
        )
