"""Resolve simulation assets relative to this checkout without writes at import."""
import os
from pathlib import Path
import yaml

libero_config_path = os.environ.get("LIBERO_CONFIG_PATH", str(Path(__file__).resolve().parents[2] / "config"))
config_file = os.path.join(libero_config_path, "config.yaml")


def get_default_path_dict(custom_location=None):
    if custom_location is None:
        benchmark_root_path = os.path.dirname(os.path.abspath(__file__))
    else:
        benchmark_root_path = custom_location

    # This is a default path for localizing all the default bddl files
    bddl_files_default_path = os.path.join(benchmark_root_path, "./bddl_files")

    # This is a default path for localizing all the default bddl files
    init_states_default_path = os.path.join(benchmark_root_path, "./init_files")

    # This is a default path for localizing all the default datasets
    dataset_default_path = os.path.join(benchmark_root_path, "../datasets")

    # This is a default path for localizing all the default assets
    assets_default_path = os.path.join(benchmark_root_path, "./assets")

    return {
        "benchmark_root": benchmark_root_path,
        "bddl_files": bddl_files_default_path,
        "init_states": init_states_default_path,
        "datasets": dataset_default_path,
        "assets": assets_default_path,
    }


def get_libero_path(query_key):
    paths = get_default_path_dict()
    config = Path(config_file)
    if config.is_file():
        with config.open(encoding="utf-8") as stream:
            for key, value in (yaml.safe_load(stream) or {}).items():
                paths[key] = config.parent / Path(value).expanduser()
    return os.path.abspath(paths[query_key])


def set_libero_default_path(custom_location=None):
    os.makedirs(libero_config_path, exist_ok=True)
    with open(config_file, "w", encoding="utf-8") as stream:
        yaml.safe_dump(get_default_path_dict(custom_location), stream)
