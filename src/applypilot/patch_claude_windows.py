"""
patch_claude_windows.py — one-time fix for `[WinError 2] The system
cannot find the file specified` when ApplyPilot tries to spawn Claude
Code on Windows.

Cause: npm installs Claude Code with a `claude.cmd` shim on Windows.
`subprocess.Popen(["claude", ...])` does not resolve that `.cmd`
extension the way cmd.exe would, so Windows can't find an executable
literally named `claude`. This patches the installed applypilot
package to call `claude.cmd` on Windows (unchanged on Mac/Linux).

Usage:
    python patch_claude_windows.py
"""
import os
import applypilot
from pathlib import Path

launcher_path = Path(applypilot.__file__).parent / "apply" / "launcher.py"

if not launcher_path.exists():
    raise SystemExit(f"Could not find: {launcher_path}")

text = launcher_path.read_text(encoding="utf-8")

old = '    cmd = [\n        "claude",\n        "--model", model,'
new = (
    '    claude_bin = "claude.cmd" if os.name == "nt" else "claude"\n'
    '    cmd = [\n        claude_bin,\n        "--model", model,'
)

if "claude_bin = " in text:
    print("Already patched -- nothing to do.")
elif old not in text:
    raise SystemExit(
        "Could not find the expected code block. The installed "
        "applypilot version may differ from what this patch expects. "
        "Paste the contents of:\n  " + str(launcher_path) +
        "\nback to Claude for a manual fix."
    )
else:
    launcher_path.write_text(text.replace(old, new), encoding="utf-8")
    print(f"Patched: {launcher_path}")
    print("Re-run your apply_one.py command now.")