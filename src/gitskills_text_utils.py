import re
import yaml

try:
    from yaml import CSafeLoader as SafeLoader
except ImportError:
    from yaml import SafeLoader

FRONT_MATTER_RE = re.compile(
    r"\A---[ \t]*\r?\n(.*?)\r?\n(?:---|\.\.\.)[ \t]*(?:\r?\n|\Z)(.*)\Z",
    flags=re.DOTALL,
)


def parse(text: str):
    if not isinstance(text, str):
        return None

    stripped = text.lstrip("\ufeff").lstrip(" \t\r\n")
    if not stripped.startswith("---"):
        return None

    match = FRONT_MATTER_RE.match(stripped)
    if match is None:
        return None

    front_matter, body = match.groups()

    try:
        metadata = yaml.load(front_matter, Loader=SafeLoader)
    except yaml.YAMLError:
        return None

    if not isinstance(metadata, dict):
        return None

    description = metadata.get("description", "")
    if description is None:
        description = ""

    return str(description).strip(), body.strip()

