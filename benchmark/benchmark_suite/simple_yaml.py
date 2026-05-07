from __future__ import annotations

from pathlib import Path

try:
    import yaml as _yaml  # type: ignore
except ModuleNotFoundError:  # pragma: no cover - exercised only when PyYAML is absent.
    _yaml = None


def _parse_scalar(value: str):
    text = value.strip()
    if text in {"null", "Null", "NULL", "~"}:
        return None
    if text in {"true", "True"}:
        return True
    if text in {"false", "False"}:
        return False
    if (text.startswith('"') and text.endswith('"')) or (text.startswith("'") and text.endswith("'")):
        return text[1:-1]
    try:
        if "." in text:
            return float(text)
        return int(text)
    except ValueError:
        return text


def _dump_scalar(value) -> str:
    if value is None:
        return "null"
    if value is True:
        return "true"
    if value is False:
        return "false"
    if isinstance(value, str):
        if value == "" or any(ch in value for ch in [":", "#", "\n", "\t", "{", "}", "[", "]"]):
            return f'"{value}"'
        return value
    return str(value)


def _parse_lines(lines: list[str], start: int = 0, indent: int = 0):
    mapping = {}
    sequence = None
    index = start
    while index < len(lines):
        raw = lines[index]
        if not raw.strip() or raw.lstrip().startswith("#"):
            index += 1
            continue
        current_indent = len(raw) - len(raw.lstrip(" "))
        if current_indent < indent:
            break
        line = raw.strip()
        if line.startswith("- "):
            if sequence is None:
                sequence = []
            item_text = line[2:]
            if not item_text:
                item, index = _parse_lines(lines, index + 1, current_indent + 2)
                sequence.append(item)
                continue
            if ":" in item_text:
                key, value = item_text.split(":", 1)
                obj = {}
                if value.strip():
                    obj[key.strip()] = _parse_scalar(value.strip())
                    index += 1
                else:
                    nested, index = _parse_lines(lines, index + 1, current_indent + 2)
                    obj[key.strip()] = nested
                while index < len(lines):
                    follow = lines[index]
                    if not follow.strip() or follow.lstrip().startswith("#"):
                        index += 1
                        continue
                    follow_indent = len(follow) - len(follow.lstrip(" "))
                    if follow_indent <= current_indent:
                        break
                    key2, value2 = follow.strip().split(":", 1)
                    if value2.strip():
                        obj[key2.strip()] = _parse_scalar(value2.strip())
                        index += 1
                    else:
                        nested, index = _parse_lines(lines, index + 1, follow_indent + 2)
                        obj[key2.strip()] = nested
                sequence.append(obj)
            else:
                sequence.append(_parse_scalar(item_text))
                index += 1
            continue

        if sequence is not None:
            break
        key, value = line.split(":", 1)
        key = key.strip()
        if value.strip():
            mapping[key] = _parse_scalar(value.strip())
            index += 1
        else:
            nested, index = _parse_lines(lines, index + 1, current_indent + 2)
            mapping[key] = nested
    return (sequence if sequence is not None else mapping), index


def safe_load(text_or_stream):
    if _yaml is not None:
        return _yaml.safe_load(text_or_stream)
    if hasattr(text_or_stream, "read"):
        content = text_or_stream.read()
    else:
        content = str(text_or_stream)
    parsed, _ = _parse_lines(content.splitlines())
    return parsed


def _dump_data(handle, value, indent: int = 0) -> None:
    prefix = " " * indent
    if isinstance(value, dict):
        for key, item in value.items():
            if isinstance(item, (dict, list)):
                handle.write(f"{prefix}{key}:\n")
                _dump_data(handle, item, indent + 2)
            else:
                handle.write(f"{prefix}{key}: {_dump_scalar(item)}\n")
    elif isinstance(value, list):
        for item in value:
            if isinstance(item, dict):
                handle.write(f"{prefix}-\n")
                _dump_data(handle, item, indent + 2)
            elif isinstance(item, list):
                handle.write(f"{prefix}-\n")
                _dump_data(handle, item, indent + 2)
            else:
                handle.write(f"{prefix}- {_dump_scalar(item)}\n")
    else:
        handle.write(f"{prefix}{_dump_scalar(value)}\n")


def safe_dump(data, stream=None, sort_keys: bool = False):
    if _yaml is not None:
        return _yaml.safe_dump(data, stream=stream, sort_keys=sort_keys)
    if sort_keys and isinstance(data, dict):
        data = {key: data[key] for key in sorted(data)}
    if stream is None:
        from io import StringIO

        buf = StringIO()
        _dump_data(buf, data)
        return buf.getvalue()
    _dump_data(stream, data)
    return None


def load_path(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        return safe_load(handle)


def dump_path(path: Path, data, *, sort_keys: bool = False) -> None:
    with path.open("w", encoding="utf-8") as handle:
        safe_dump(data, stream=handle, sort_keys=sort_keys)
