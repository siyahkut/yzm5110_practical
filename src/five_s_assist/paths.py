from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

def repo_path(value: str) -> Path:
    p = Path(value)
    if p.is_absolute() or p.drive or '\\' in value:
        raise ValueError(f'Use repository-relative POSIX path: {value}')
    resolved = (ROOT / p).resolve()
    if not resolved.is_relative_to(ROOT):
        raise ValueError(f'Path outside repository: {value}')
    return resolved
