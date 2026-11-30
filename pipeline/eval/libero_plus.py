"""LIBERO-Plus metadata, isolated environment paths, stratified sampling, and aggregation."""
import hashlib
import os
from pathlib import Path
import random
import re

BENCHMARK_CHOICES = ("libero", "libero_plus")
PROMPT_MODE_CHOICES = ("raw", "clean")

PERTURBATION_CATEGORIES = (
    "Objects Layout",
    "Camera Viewpoints",
    "Robot Initial States",
    "Language Instructions",
    "Light Conditions",
    "Background Textures",
    "Sensor Noise",
)

PERTURBATION_ALIASES = {
    "objects layout": "Objects Layout",
    "objects_layout": "Objects Layout",
    "object layout": "Objects Layout",
    "object_layout": "Objects Layout",
    "layout": "Objects Layout",
    "camera viewpoints": "Camera Viewpoints",
    "camera_viewpoints": "Camera Viewpoints",
    "camera viewpoint": "Camera Viewpoints",
    "camera_viewpoint": "Camera Viewpoints",
    "camera": "Camera Viewpoints",
    "viewpoints": "Camera Viewpoints",
    "robot initial states": "Robot Initial States",
    "robot_initial_states": "Robot Initial States",
    "robot initial state": "Robot Initial States",
    "robot_initial_state": "Robot Initial States",
    "robot init": "Robot Initial States",
    "robot_init": "Robot Initial States",
    "language instructions": "Language Instructions",
    "language_instructions": "Language Instructions",
    "language instruction": "Language Instructions",
    "language_instruction": "Language Instructions",
    "language": "Language Instructions",
    "light conditions": "Light Conditions",
    "light_conditions": "Light Conditions",
    "light condition": "Light Conditions",
    "light_condition": "Light Conditions",
    "light": "Light Conditions",
    "lighting": "Light Conditions",
    "background textures": "Background Textures",
    "background_textures": "Background Textures",
    "background texture": "Background Textures",
    "background_texture": "Background Textures",
    "background": "Background Textures",
    "sensor noise": "Sensor Noise",
    "sensor_noise": "Sensor Noise",
    "noise": "Sensor Noise",
}

_NOISE_LEVEL_RE = re.compile(r"_noise_(\d+)(?:$|\b)")


def libero_plus_root(workspace):
    """Return the isolated LIBERO-Plus checkout path inside the workspace."""
    return Path(workspace) / "tools/libero-plus"


def libero_plus_env_python(workspace):
    """Return the isolated LIBERO-Plus Python 3.8 interpreter path."""
    return Path(workspace) / "tools/libero-plus-env/bin/python"


def task_classification_path(workspace):
    """Return the path to LIBERO-Plus task_classification.json."""
    return libero_plus_root(workspace) / "libero/libero/benchmark/task_classification.json"


def _append_search_paths(existing, additions):
    parts = [p for p in existing.split(os.pathsep) if p] if existing else []
    for item in additions:
        item_str = str(item)
        if item_str not in parts:
            parts.append(item_str)
    return os.pathsep.join(parts)


def magick_runtime_env(workspace, base_env=None):
    """Return environment variable overrides needed for user-space libMagickWand under tools/magick."""
    env = dict(os.environ if base_env is None else base_env)
    magick_root = Path(workspace) / "tools/magick/usr"
    lib_dir = magick_root / "lib"
    if not lib_dir.is_dir():
        return env

    lib_paths = [lib_dir]
    arch_dir = lib_dir / "x86_64-linux-gnu"
    if arch_dir.is_dir():
        lib_paths.append(arch_dir)

    env["LD_LIBRARY_PATH"] = _append_search_paths(env.get("LD_LIBRARY_PATH", ""), lib_paths)
    env.setdefault("MAGICK_HOME", str(magick_root))

    coder_dirs = sorted(lib_dir.glob("*/modules-Q16*/coders")) or sorted(lib_dir.glob("*/*/modules-Q16*/coders"))
    filter_dirs = sorted(lib_dir.glob("*/modules-Q16*/filters")) or sorted(lib_dir.glob("*/*/modules-Q16*/filters"))
    config_dirs = sorted(magick_root.glob("**/config-Q16*"))

    if coder_dirs:
        env.setdefault("MAGICK_CODER_MODULE_PATH", str(coder_dirs[0]))
    if filter_dirs:
        env.setdefault("MAGICK_CODER_FILTER_PATH", str(filter_dirs[0]))
    if config_dirs:
        env.setdefault("MAGICK_CONFIGURE_PATH", str(config_dirs[0]))
    return env


def normalize_perturbations(perturbations):
    """Normalize CLI perturbation names or aliases into canonical LIBERO-Plus categories."""
    if not perturbations:
        return list(PERTURBATION_CATEGORIES)

    tokens = []
    for raw in perturbations:
        for piece in str(raw).split(","):
            cleaned = piece.strip()
            if cleaned:
                tokens.append(cleaned)

    if not tokens:
        return list(PERTURBATION_CATEGORIES)

    resolved = []
    seen = set()
    for token in tokens:
        key = token.lower().replace("-", "_")
        if key == "all":
            return list(PERTURBATION_CATEGORIES)
        canonical = PERTURBATION_ALIASES.get(key) or PERTURBATION_ALIASES.get(token.lower())
        if canonical is None:
            valid = ", ".join(PERTURBATION_CATEGORIES)
            raise ValueError(f"Unknown LIBERO-Plus perturbation {token!r}. Valid values: {valid}")
        if canonical not in seen:
            seen.add(canonical)
            resolved.append(canonical)
    return resolved


def load_task_classification(workspace, classification_file=None):
    """Load LIBERO-Plus task_classification.json grouped by suite name."""
    import json

    path = Path(classification_file) if classification_file else task_classification_path(workspace)
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing LIBERO-Plus task classification at {path}. Run: bash scripts/setup_libero_plus_env.sh"
        )
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Invalid task_classification.json format in {path}: expected mapping")

    normalized = {}
    for suite_name, entries in data.items():
        if not isinstance(entries, list):
            raise ValueError(f"Invalid entry list for suite {suite_name!r} in {path}")
        suite_entries = []
        for idx, entry in enumerate(entries):
            if not isinstance(entry, dict) or "category" not in entry:
                raise ValueError(f"Invalid task metadata at {suite_name}[{idx}] in {path}")
            suite_entries.append({
                "task_id": idx,
                "name": str(entry.get("name", f"task_{idx}")),
                "category": str(entry["category"]),
                "difficulty_level": entry.get("difficulty_level"),
            })
        normalized[str(suite_name)] = suite_entries
    return normalized


def select_libero_plus_tasks(
    classification_by_suite,
    suites,
    *,
    perturbations=None,
    sample_per_category=None,
    seed=7,
):
    """Deterministically select per-suite task descriptors for LIBERO-Plus evaluation."""
    if sample_per_category is not None and int(sample_per_category) <= 0:
        raise ValueError(f"--sample-per-category must be positive, got {sample_per_category}")

    allowed_categories = normalize_perturbations(perturbations)
    allowed_set = set(allowed_categories)
    sample_count = None if sample_per_category is None else int(sample_per_category)

    selected = {}
    for suite_name in suites:
        if suite_name not in classification_by_suite:
            raise ValueError(f"Suite {suite_name!r} not found in LIBERO-Plus task_classification.json")
        entries = classification_by_suite[suite_name]

        by_category = {}
        for entry in entries:
            category = entry["category"]
            if category in allowed_set:
                by_category.setdefault(category, []).append(entry)

        suite_selected = []
        for category in allowed_categories:
            pool = sorted(
                by_category.get(category, []),
                key=lambda item: (int(item["task_id"]), item["name"]),
            )
            if not pool:
                continue
            if sample_count is None or sample_count >= len(pool):
                chosen = pool
            else:
                digest = hashlib.sha256(f"{seed}:{suite_name}:{category}".encode("utf-8")).hexdigest()
                rng = random.Random(int(digest[:16], 16))
                chosen = sorted(rng.sample(pool, sample_count), key=lambda item: int(item["task_id"]))
            suite_selected.extend(chosen)

        suite_selected.sort(key=lambda item: int(item["task_id"]))
        selected[suite_name] = suite_selected
    return selected


def sensor_noise_weight_multiplier(category, task_name=""):
    """Weight heavy CPU/Wand perturbations (glass_blur/zoom_blur/motion_blur) for LPT scheduling."""
    if category != "Sensor Noise":
        return 1
    match = _NOISE_LEVEL_RE.search(str(task_name))
    if not match:
        return 4
    level = int(match.group(1))
    if 41 <= level <= 50:
        return 80
    if 21 <= level <= 30:
        return 20
    if 1 <= level <= 10:
        return 5
    return 1


def patch_libero_plus_env_args(args, kwargs):
    """Coerce Path values in OffScreenRenderEnv arguments to str for LIBERO-Plus compatibility."""
    clean_args = tuple(str(arg) if isinstance(arg, os.PathLike) else arg for arg in args)
    clean_kwargs = {
        key: (str(val) if isinstance(val, os.PathLike) else val)
        for key, val in kwargs.items()
    }
    return clean_args, clean_kwargs


def clamp_video_path(uri, max_name_len=180):
    """Truncate overly long video filenames cleanly to stay below filesystem NAME_MAX limits."""
    path = Path(uri)
    name = path.name
    if len(name) <= max_name_len:
        return uri
    stem = path.stem
    suffix = path.suffix or ".mp4"
    digest = hashlib.sha256(name.encode("utf-8")).hexdigest()[:8]
    keep = max(16, max_name_len - len(suffix) - len(digest) - 1)
    truncated = f"{stem[:keep]}_{digest}{suffix}"
    new_path = path.with_name(truncated)
    return new_path if isinstance(uri, os.PathLike) else str(new_path)


def extract_clean_prompt(env, fallback):
    """Return LIBERO environment's clean BDDL language instruction when available."""
    for candidate in (env, getattr(env, "env", None)):
        text = getattr(candidate, "language_instruction", None)
        if isinstance(text, str) and text.strip():
            return text.strip()
    return fallback


def summarize_by_perturbation(reports):
    """Aggregate shard or task reports across LIBERO-Plus 7 perturbation dimensions."""
    buckets = {}
    ordered_categories = list(PERTURBATION_CATEGORIES)
    for category in ordered_categories:
        buckets[category] = {
            "category": category,
            "tasks": set(),
            "episodes": 0,
            "successes": 0,
            "duration_s": 0.0,
            "env_init_s": 0.0,
            "step_s": 0.0,
            "policy_s": 0.0,
            "step_count": 0,
        }

    for report in reports:
        category = report.get("perturbation") or "Unknown"
        if category not in buckets:
            buckets[category] = {
                "category": category,
                "tasks": set(),
                "episodes": 0,
                "successes": 0,
                "duration_s": 0.0,
                "env_init_s": 0.0,
                "step_s": 0.0,
                "policy_s": 0.0,
                "step_count": 0,
            }
            ordered_categories.append(category)

        bucket = buckets[category]
        bucket["tasks"].add((report.get("suite", ""), int(report.get("task_id", 0))))
        episodes = report.get("episodes_completed")
        if episodes is None:
            episodes = report.get("episodes", 0)
        successes = report.get("episodes_succeeded")
        if successes is None:
            successes = report.get("successes", 0)
        duration = report.get("elapsed_seconds")
        if duration is None:
            duration = report.get("duration_s", 0.0)
        stages = report.get("stage_timing")
        if not isinstance(stages, dict):
            stages = {}

        bucket["episodes"] += int(episodes or 0)
        bucket["successes"] += int(successes or 0)
        bucket["duration_s"] += float(duration or 0.0)
        bucket["env_init_s"] += float(stages.get("env_init_s", report.get("env_init_s", 0.0)) or 0.0)
        bucket["step_s"] += float(stages.get("sim_step_render_s", report.get("step_s", 0.0)) or 0.0)
        bucket["policy_s"] += float(stages.get("rpc_wait_s", report.get("policy_s", 0.0)) or 0.0)
        bucket["step_count"] += int(report.get("step_count", 0) or 0)

    summary = {}
    for category in ordered_categories:
        bucket = buckets[category]
        episodes = bucket["episodes"]
        summary[category] = {
            "tasks": len(bucket["tasks"]),
            "episodes": episodes,
            "successes": bucket["successes"],
            "success_rate": (bucket["successes"] / episodes) if episodes else 0.0,
            "duration_s": round(bucket["duration_s"], 3),
            "env_init_s": round(bucket["env_init_s"], 3),
            "step_s": round(bucket["step_s"], 3),
            "policy_s": round(bucket["policy_s"], 3),
            "step_count": bucket["step_count"],
        }
    return summary
