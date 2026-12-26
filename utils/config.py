"""Small YAML configurations; relative paths are anchored to this repository."""
from pathlib import Path
import json
import yaml

ROOT = Path(__file__).resolve().parents[1]


def path(value):
    p = Path(value).expanduser()
    return p if p.is_absolute() else ROOT / p


def load_config(filename, overrides=()):
    config = yaml.safe_load(path(filename).read_text())
    config['paths'] = dict(yaml.safe_load((ROOT / 'config/paths.yaml').read_text()), **config.get('paths', {}))
    for override in overrides:
        key, value = override.split('=', 1)
        section = config
        parts = key.split('.')
        for part in parts[:-1]:
            if part not in section or not isinstance(section[part], dict):
                raise ValueError(f'Unknown configuration section: {key}')
            section = section[part]
        if parts[-1] not in section:
            raise ValueError(f'Unknown configuration key: {key}')
        parsed = yaml.safe_load(value)
        if isinstance(section[parts[-1]], float) and isinstance(parsed, str):
            parsed = float(parsed)  # PyYAML otherwise treats e.g. 1e-6 as text.
        section[parts[-1]] = parsed
    if 'checkpoint' in config and config['checkpoint'] is None:
        config['checkpoint'] = config['paths']['student_checkpoint']
    return config


def write_json(filename, data):
    filename = Path(filename)
    filename.parent.mkdir(parents=True, exist_ok=True)
    temporary = filename.with_suffix(filename.suffix + '.tmp')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    temporary.replace(filename)
