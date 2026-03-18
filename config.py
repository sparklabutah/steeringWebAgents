"""Runtime config loaded from process env and .env."""

import os
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent
ENV_PATH = ROOT_DIR / ".env"
_LOADED = False


def load_dotenv():
    global _LOADED
    if _LOADED:
        return
    _LOADED = True
    if not ENV_PATH.exists():
        return
    for raw_line in ENV_PATH.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key:
            continue
        if value and value[0] == value[-1] and value[0] in {'"', "'"}:
            value = value[1:-1]
        os.environ.setdefault(key, os.path.expanduser(os.path.expandvars(value)))


def env_opt_str(name):
    load_dotenv()
    value = os.environ.get(name)
    if value is None or value == "":
        return None
    return value


def env_str(name, default=None):
    value = env_opt_str(name)
    if value is not None:
        return value
    if default is not None:
        return default
    raise RuntimeError(f"Missing environment variable: {name}")


def env_opt_int(name):
    value = env_opt_str(name)
    if value is None:
        return None
    return int(value)


def env_int(name, default=None):
    value = env_opt_int(name)
    if value is not None:
        return value
    if default is not None:
        return default
    raise RuntimeError(f"Missing environment variable: {name}")


def env_opt_float(name):
    value = env_opt_str(name)
    if value is None:
        return None
    return float(value)


def env_float(name, default=None):
    value = env_opt_float(name)
    if value is not None:
        return value
    if default is not None:
        return default
    raise RuntimeError(f"Missing environment variable: {name}")


def env_flag(name, default=None):
    value = env_opt_str(name)
    if value is None:
        if default is None:
            raise RuntimeError(f"Missing environment variable: {name}")
        value = str(default)
    value = value.strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Invalid boolean for {name}: {value}")


def env_opt_path(name):
    value = env_opt_str(name)
    if value is None:
        return None
    return os.path.expanduser(os.path.expandvars(value))


def env_path(name, default=None):
    value = env_opt_path(name)
    if value is not None:
        return value
    if default is not None:
        return os.path.expanduser(os.path.expandvars(default))
    raise RuntimeError(f"Missing environment variable: {name}")


def env_int_list(name, default=None):
    raw = env_opt_str(name)
    if raw is None:
        if default is None:
            raise RuntimeError(f"Missing environment variable: {name}")
        raw = default
    return [int(part.strip()) for part in raw.split(",") if part.strip()]


load_dotenv()
