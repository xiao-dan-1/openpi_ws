"""Select the local Python 3.8 LIBERO runtime and configure native rendering backends."""
import os
from pathlib import Path
import sys
import sysconfig


def add_runtime_arguments(parser):
    parser.add_argument("--render-backend", choices=["osmesa", "egl"],
                        help="MuJoCo rendering backend (default: osmesa)")


def dispatch_simulation(parser, args, *, module, workspace):
    """Ensure the process runs inside the selected LIBERO Python 3.8 runtime."""
    if args.render_backend is None:
        args.render_backend = "osmesa"
    benchmark = getattr(args, "benchmark", None) or "libero"
    if benchmark == "libero":
        _ensure_local_runtime(parser, module, workspace, args.render_backend)
    else:
        _ensure_local_runtime(parser, module, workspace, args.render_backend, benchmark=benchmark)
    return False


def _ensure_local_runtime(parser, module, workspace, backend, benchmark="libero"):
    from pipeline.eval.libero_plus import magick_runtime_env

    current_python = Path(sys.executable)
    is_libero_plus = benchmark == "libero_plus"
    target_env_dir = Path(workspace) / ("tools/libero-plus-env" if is_libero_plus else "tools/libero-env")
    local_python = target_env_dir / "bin/python"
    setup_script = "scripts/setup_libero_plus_env.sh" if is_libero_plus else "scripts/setup_libero_env.sh"

    python = current_python
    python38 = sys.version_info[:2] == (3, 8)
    wrong_venv = (
        Path(sys.prefix).resolve() != target_env_dir.resolve()
        if is_libero_plus
        else Path(sys.prefix).name == "libero-plus-env"
    )
    if ((not python38 or sys.prefix == sys.base_prefix or wrong_venv)
            and local_python.is_file() and os.access(local_python, os.X_OK)):
        python = local_python
    if python == current_python and not python38:
        label = "LIBERO-Plus" if is_libero_plus else "LIBERO"
        parser.error(f"{label} requires Python 3.8. Run: bash {setup_script}")

    env = os.environ.copy()
    original_library_path = env.get("LD_LIBRARY_PATH")
    if is_libero_plus:
        env = magick_runtime_env(workspace, env)
    if backend == "osmesa":
        multiarch = sysconfig.get_config_var("MULTIARCH") or ""
        library_dir = Path(workspace) / "tools/osmesa/usr/lib" / multiarch
        if (library_dir / "libOSMesa.so.8").is_file():
            current_paths = env.get("LD_LIBRARY_PATH")
            paths = current_paths.split(os.pathsep) if current_paths else []
            if str(library_dir) not in paths:
                env["LD_LIBRARY_PATH"] = os.pathsep.join([*paths, str(library_dir)])

    if python != current_python or env.get("LD_LIBRARY_PATH") != original_library_path:
        # The dynamic loader reads LD_LIBRARY_PATH at process startup.
        try:
            os.execve(python, [str(python), "-B", "-u", "-m", module, *sys.argv[1:]], env)
        except OSError as error:
            parser.error(f"Could not start LIBERO with {python}: {error}")
