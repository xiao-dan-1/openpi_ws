"""Select the local Python 3.8 LIBERO runtime and configure native rendering backends."""
import os
from pathlib import Path
import sys
import sysconfig


def add_runtime_arguments(parser):
    parser.add_argument("--render-backend", choices=["osmesa", "egl"],
                        help="MuJoCo rendering backend (default: osmesa)")


def dispatch_simulation(parser, args, *, module, workspace):
    """Ensure the process runs inside tools/libero-env with the requested rendering backend."""
    if args.render_backend is None:
        args.render_backend = "osmesa"
    _ensure_local_runtime(parser, module, workspace, args.render_backend)
    return False


def _ensure_local_runtime(parser, module, workspace, backend):
    current_python = Path(sys.executable)
    local_python = Path(workspace) / "tools/libero-env/bin/python"
    python = current_python
    python38 = sys.version_info[:2] == (3, 8)
    if ((not python38 or sys.prefix == sys.base_prefix)
            and local_python.is_file() and os.access(local_python, os.X_OK)):
        python = local_python
    if python == current_python and not python38:
        parser.error("LIBERO requires Python 3.8. Run: bash scripts/setup_libero_env.sh")

    env = os.environ.copy()
    original_library_path = env.get("LD_LIBRARY_PATH")
    if backend == "osmesa":
        multiarch = sysconfig.get_config_var("MULTIARCH") or ""
        library_dir = Path(workspace) / "tools/osmesa/usr/lib" / multiarch
        if (library_dir / "libOSMesa.so.8").is_file():
            paths = original_library_path.split(os.pathsep) if original_library_path else []
            if str(library_dir) not in paths:
                env["LD_LIBRARY_PATH"] = os.pathsep.join([*paths, str(library_dir)])

    if python != current_python or env.get("LD_LIBRARY_PATH") != original_library_path:
        # The dynamic loader reads LD_LIBRARY_PATH at process startup.
        try:
            os.execve(python, [str(python), "-B", "-u", "-m", module, *sys.argv[1:]], env)
        except OSError as error:
            parser.error(f"Could not start LIBERO with {python}: {error}")
