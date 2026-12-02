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
NUMBA_NOISE_DISABLE_ENV = "OPENPI_DISABLE_NUMBA_NOISE"
_NUMBA_NOISE_KERNELS = {}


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


_GLASS_BLUR_PARAMS = (
    (0.5, 1, 3),
    (0.7, 1, 3),
    (0.9, 2, 3),
    (1.0, 2, 2),
    (1.1, 3, 2),
    (1.3, 3, 2),
    (1.5, 4, 2),
    (1.8, 4, 2),
    (2.2, 5, 1),
    (2.5, 5, 1),
)


def _build_numba_noise_kernels():
    """Compile and cache Numba njit kernels for LIBERO-Plus glass_blur and zoom_blur."""
    cached = _NUMBA_NOISE_KERNELS.get("kernels")
    if cached is not None:
        return cached

    import numba
    import numpy as np

    @numba.njit(cache=False)
    def _glass_blur_shuffle(x, draws, max_delta):
        iters = draws.shape[0]
        height_x = x.shape[0]
        weight_x = x.shape[1]
        channels = x.shape[2]
        for i in range(iters):
            hi_idx = 0
            for h in range(height_x - max_delta, max_delta, -1):
                wi_idx = 0
                for w in range(weight_x - max_delta, max_delta, -1):
                    dx = draws[i, hi_idx, wi_idx, 0]
                    dy = draws[i, hi_idx, wi_idx, 1]
                    h_prime = h + dy
                    w_prime = w + dx
                    # Match NumPy view-copy semantics in upstream env_wrapper.py (`x[h, w], x[h', w'] = ...`).
                    for ch in range(channels):
                        x[h, w, ch] = x[h_prime, w_prime, ch]
                    wi_idx += 1
                hi_idx += 1

    @numba.njit(cache=False)
    def _zoom_blur_accum(x, out, zoom_factors):
        h = x.shape[0]
        w = x.shape[1]
        channels = x.shape[2]
        for zi in range(len(zoom_factors)):
            zf = float(zoom_factors[zi])
            ch = int(np.ceil(h / zf))
            top = (h - ch) // 2
            zh = int(round(ch * zf))
            zw = zh
            trim_top = (zh - h) // 2
            trim_left = (zw - w) // 2
            scale_r = (ch - 1.0) / (zh - 1.0) if zh > 1 else 0.0
            scale_c = (ch - 1.0) / (zw - 1.0) if zw > 1 else 0.0
            for oy in range(h):
                out_r = trim_top + oy
                in_r = out_r * scale_r
                if in_r < 0.0 or in_r > (ch - 1):
                    continue
                r0 = int(np.floor(in_r))
                r1 = r0 + 1 if r0 + 1 < ch else r0
                dr = in_r - r0
                sr0 = top + r0
                sr1 = top + r1
                for ox in range(w):
                    out_c = trim_left + ox
                    in_c = out_c * scale_c
                    if in_c < 0.0 or in_c > (ch - 1):
                        continue
                    c0 = int(np.floor(in_c))
                    c1 = c0 + 1 if c0 + 1 < ch else c0
                    dc = in_c - c0
                    sc0 = top + c0
                    sc1 = top + c1
                    w00 = (1.0 - dr) * (1.0 - dc)
                    w01 = (1.0 - dr) * dc
                    w10 = dr * (1.0 - dc)
                    w11 = dr * dc
                    for ch_idx in range(channels):
                        val = (
                            w00 * x[sr0, sc0, ch_idx]
                            + w01 * x[sr0, sc1, ch_idx]
                            + w10 * x[sr1, sc0, ch_idx]
                            + w11 * x[sr1, sc1, ch_idx]
                        )
                        out[oy, ox, ch_idx] += np.float32(val)

    kernels = (_glass_blur_shuffle, _zoom_blur_accum)
    _NUMBA_NOISE_KERNELS["kernels"] = kernels
    return kernels


def install_numba_noise_kernels(env_wrapper_module=None):
    """Monkey-patch LIBERO-Plus glass_blur and zoom_blur with bitwise-equivalent Numba kernels."""
    if os.environ.get(NUMBA_NOISE_DISABLE_ENV, "").strip().lower() in ("1", "true", "yes"):
        return False

    try:
        import importlib
        import numpy as np

        if env_wrapper_module is None:
            env_wrapper_module = importlib.import_module("libero.libero.envs.env_wrapper")

        gaussian_fn = getattr(env_wrapper_module, "gaussian", None)
        if gaussian_fn is None:
            from skimage.filters import gaussian as gaussian_fn

        glass_shuffle_fn, zoom_accum_fn = _build_numba_noise_kernels()
    except ImportError:
        return False

    if not (hasattr(env_wrapper_module, "glass_blur") and hasattr(env_wrapper_module, "zoom_blur")):
        return False
    if getattr(env_wrapper_module, "_openpi_numba_noise_patched", False):
        return True

    orig_glass_blur = env_wrapper_module.glass_blur
    orig_zoom_blur = env_wrapper_module.zoom_blur

    def fast_glass_blur(x, severity=1):
        arr_in = np.array(x)
        if arr_in.ndim != 3:
            return orig_glass_blur(x, severity=severity)
        sigma, max_delta, iters = _GLASS_BLUR_PARAMS[severity - 1]
        arr = np.uint8(gaussian_fn(arr_in / 255.0, sigma=sigma, channel_axis=-1) * 255)
        height_x, weight_x = arr.shape[0], arr.shape[1]
        h_cnt = max(0, height_x - 2 * max_delta)
        w_cnt = max(0, weight_x - 2 * max_delta)
        if iters > 0 and h_cnt > 0 and w_cnt > 0:
            draws = np.random.randint(-max_delta, max_delta, size=(iters, h_cnt, w_cnt, 2))
            glass_shuffle_fn(arr, draws, max_delta)
        return np.clip(gaussian_fn(arr / 255.0, sigma=sigma, channel_axis=-1), 0, 1) * 255

    def fast_zoom_blur(x, severity=1):
        arr = (np.array(x) / 255.0).astype(np.float32)
        if arr.ndim != 3 or arr.shape[0] != arr.shape[1]:
            return orig_zoom_blur(x, severity=severity)
        zoom_factors = (
            np.arange(1, 1.11, 0.01),
            np.arange(1, 1.16, 0.01),
            np.arange(1, 1.21, 0.02),
            np.arange(1, 1.26, 0.02),
            np.arange(1, 1.31, 0.03),
            np.arange(1, 1.36, 0.01),
            np.arange(1, 1.41, 0.01),
            np.arange(1, 1.46, 0.02),
            np.arange(1, 1.51, 0.02),
            np.arange(1, 1.56, 0.03),
        )[severity - 1]
        out = np.zeros_like(arr)
        zoom_accum_fn(arr, out, np.asarray(zoom_factors, dtype=np.float64))
        arr = (arr + out) / (len(zoom_factors) + 1)
        return np.clip(arr, 0, 1) * 255

    env_wrapper_module._openpi_orig_glass_blur = orig_glass_blur
    env_wrapper_module._openpi_orig_zoom_blur = orig_zoom_blur
    env_wrapper_module._openpi_numba_noise_patched = True
    env_wrapper_module.glass_blur = fast_glass_blur
    env_wrapper_module.zoom_blur = fast_zoom_blur
    return True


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
