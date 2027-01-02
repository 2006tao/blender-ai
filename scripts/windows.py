"""Windows entry point. Bootstrapping uses only the Python standard library."""
import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import tomllib
import urllib.error
import urllib.request
import webbrowser
import zipfile

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / ".runtime"
PYTHON = ROOT / ".venv/Scripts/python.exe"
STOP = RUNTIME / "stop"
BLENDER = "blender-4.5.18-windows-x64"
# https://download.blender.org/release/Blender4.5/blender-4.5.18.sha256
SHA256 = "a30713554b8fe83e92114d7792a75cbc5204333b6edd886852c82195572a6c34"


def run(*cmd):
    env = os.environ.copy()
    env["WORLDFORGE_DEEPSEEK_API_KEY"] = ""
    env["WORLDFORGE_GEMINI_API_KEY"] = ""
    subprocess.run(cmd, cwd=ROOT, check=True, env=env)


def install_blender():
    url = f"https://download.blender.org/release/Blender4.5/{BLENDER}.zip"
    archive = RUNTIME / f"{BLENDER}.zip.part"
    size = 398359975
    offset = archive.stat().st_size if archive.exists() else 0
    if offset < size:
        print(f"Downloading {url} ({offset / 1e6:.1f} of 398 MB)", flush=True)
        request = urllib.request.Request(url, headers={"Range": f"bytes={offset}-"})
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                if response.status == 206 and not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                    raise SystemExit("Unexpected Blender download range.")
                with archive.open("ab" if response.status == 206 else "wb") as out:
                    shutil.copyfileobj(response, out)
        except OSError as exc:
            raise SystemExit(f"{exc}. Run install --download-blender again to resume.") from exc
    if archive.stat().st_size < size:
        raise SystemExit("Incomplete download. Run install --download-blender again to resume.")
    with archive.open("rb") as stream:
        valid = hashlib.file_digest(stream, "sha256").hexdigest() == SHA256
    if not valid:
        archive.unlink()
        raise SystemExit("Blender SHA-256 mismatch. Download discarded.")
    # Bundled extensions can exceed MAX_PATH in a nested checkout.
    runtime = Path("\\\\?\\" + str(RUNTIME)) if RUNTIME.drive.endswith(":") else RUNTIME
    with tempfile.TemporaryDirectory(dir=runtime) as tmp:
        with zipfile.ZipFile(archive) as z:
            z.extractall(tmp)
        (Path(tmp) / BLENDER).rename(runtime / "blender")
    archive.unlink()


def build_web(install=False):
    npm = shutil.which("npm.cmd")
    if not npm:
        raise SystemExit("Install Node.js with npm, then reopen the terminal.")
    if install:
        for folder in (".", "web"):
            run(npm, "--prefix", folder, "ci", "--no-audit", "--no-fund",
                "--ignore-scripts", "--replace-registry-host=always")
        shutil.copytree(ROOT / "web/node_modules/three/examples/jsm/libs/draco/gltf",
                        ROOT / "web/public/draco", dirs_exist_ok=True)
    run(npm, "--prefix", "web", "run", "build")


def install(download):
    from server.config import detect_blender

    if not PYTHON.exists():
        run(sys.executable, "-m", "venv", ROOT / ".venv")
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    run(PYTHON, "-m", "pip", "install", *project["dependencies"], *project["optional-dependencies"]["dev"])
    build_web(install=True)
    if not detect_blender() and download:
        install_blender()
    if not detect_blender():
        raise SystemExit("Set WORLDFORGE_BLENDER_PATH or run windows.cmd install --download-blender")
    run(detect_blender(), "--version")


def test(skip_xiangyang):
    from server.config import detect_xiangyang_dir

    if not skip_xiangyang and not detect_xiangyang_dir():
        raise SystemExit("Set WORLDFORGE_XIANGYANG_DIR or use test --skip-xiangyang for M0-M4.")
    if not os.environ.get("WORLDFORGE_CHROME"):
        for key in ("ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA"):
            if key in os.environ:
                chrome = Path(os.environ[key]) / "Google/Chrome/Application/chrome.exe"
                if chrome.is_file():
                    os.environ["WORLDFORGE_CHROME"] = str(chrome)
                    break
        else:
            raise SystemExit("Set WORLDFORGE_CHROME to the full path of chrome.exe.")
    build_web()
    os.environ["WORLDFORGE_DATA_DIR"] = str(RUNTIME / "pytest-data")
    os.environ["WORLDFORGE_DEFAULT_MODE"] = "replay"
    os.environ["WORLDFORGE_LLM_PROVIDER"] = "deepseek"
    ignore = ["--ignore=tests/test_xiangyang.py"] if skip_xiangyang else []
    run(PYTHON, "-m", "pytest", "-q", *ignore)
    run("node", "tests/e2e/run_e2e.mjs", *(["--skip-xiangyang"] if skip_xiangyang else []))


async def start(open_browser):
    import uvicorn
    from server.config import detect_blender

    if not detect_blender():
        raise SystemExit("Blender not found. Run windows.cmd install --download-blender")
    if not (ROOT / "web/dist/index.html").is_file() or os.getenv("WORLDFORGE_REBUILD_WEB") == "1":
        build_web()
    port = int(os.getenv("WORLDFORGE_PORT", "8765"))
    url = f"http://127.0.0.1:{port}"
    local = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with local.open(url + "/health", timeout=2) as res:
            health = json.load(res)
        if not (health.get("webBuilt") and health.get("blender") and "xiangyang" in health):
            raise SystemExit(f"Port {port} already in use.")
    except urllib.error.HTTPError:
        raise SystemExit(f"Port {port} already in use.")
    except urllib.error.URLError:
        pass
    else:
        print(f"Already running at {url}")
        if open_browser:
            webbrowser.open(url)
        return

    STOP.unlink(missing_ok=True)
    config = uvicorn.Config("server.app:app", host="127.0.0.1", port=port, timeout_graceful_shutdown=3)
    server = uvicorn.Server(config)
    task = asyncio.create_task(server.serve())
    while not task.done() and not server.started:
        await asyncio.sleep(0.1)
    if server.started:
        print(f"blender-ai: {url}   Ctrl+C or windows.cmd stop", flush=True)
        if open_browser:
            webbrowser.open(url)
    while not task.done():
        if STOP.exists():
            STOP.unlink(missing_ok=True)
            server.should_exit = True
            break
        await asyncio.sleep(0.4)
    await task


def main():
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="action")
    commands.add_parser("install").add_argument("--download-blender", action="store_true")
    commands.add_parser("start").add_argument("--no-browser", action="store_true")
    commands.add_parser("stop")
    commands.add_parser("test").add_argument("--skip-xiangyang", action="store_true")
    commands.add_parser("reset")
    args = parser.parse_args()
    RUNTIME.mkdir(exist_ok=True)
    if args.action == "install":
        install(args.download_blender)
    elif args.action == "stop":
        STOP.touch()
    elif not PYTHON.exists():
        parser.error("Run windows.cmd install first.")
    elif args.action == "test":
        test(args.skip_xiangyang)
    elif args.action == "reset":
        if input("Reset demo history and clear temporary observations? [y/N] ").lower() == "y":
            run(PYTHON, "-m", "server.reset")
    else:
        asyncio.run(start(not getattr(args, "no_browser", False)))


if __name__ == "__main__":
    main()
