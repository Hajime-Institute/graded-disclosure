from pathlib import Path
import re

_TEMPLATE_CACHE = None


def _load_templates():
    global _TEMPLATE_CACHE
    if _TEMPLATE_CACHE is not None:
        return _TEMPLATE_CACHE

    templates = {}
    docs_dir = Path(__file__).resolve().parents[1] / "docs"
    base_path = docs_dir / "prompts.txt"
    extra_paths = sorted(docs_dir.glob("prompts_*.txt"))
    paths = [base_path] + [p for p in extra_paths if p != base_path]

    def _merge_file(path: Path):
        if not path.exists():
            return
        current = None
        lines = []
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if line.startswith("[") and line.endswith("]") and len(line) > 2:
                if current:
                    templates[current] = "\n".join(lines).strip()
                current = line.strip("[]")
                lines = []
                continue
            if current is not None:
                lines.append(raw_line)
        if current:
            templates[current] = "\n".join(lines).strip()

    for path in paths:
        _merge_file(path)

    _TEMPLATE_CACHE = templates
    return templates


def render_template(name, **kwargs):
    templates = _load_templates()
    template = templates.get(name)
    if template is None:
        return None

    def _replace(match):
        key = match.group(1)
        if key in kwargs:
            return str(kwargs[key])
        return match.group(0)

    return re.sub(r"\{([a-zA-Z0-9_]+)\}", _replace, template)
