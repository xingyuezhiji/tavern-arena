#!/usr/bin/env python3
"""OpenI entry: build the 37.2 engine from the bundled fork source, then run the
PPO league (ppo_league.py) with the real-human 37.2 opponent library.

Startup command (OpenI job):
    cd /data/model/openi_372_league && python3 openi_league_train.py

Environment / template parameters:
    TAVERN_DATA_JSONL    opponent library jsonl (default /data/dataset/firestone_372_library.jsonl)
    TAVERN_INIT_CKPT     warm-start checkpoint   (default warmstart/tavern_ppo_final.pt in this package)
    TAVERN_OUTPUT_DIR    output dir              (default /output/league_372)
    TAVERN_LEAGUE_DEVICE accel|cpu               (default accel -> cuda if available)
    --key value pairs are forwarded to ppo_league.py train (rounds, games, mix, lr, ...)
"""
from __future__ import annotations

import json
import os
import platform
import re
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENGINE_SRC = HERE / "taverngym_372_src"


def log(msg):
    print(f"[openi_league] {msg}", flush=True)


def _default_rust_mirrors() -> list[tuple[str, str]]:
    """Rust distribution mirrors as (dist_server, update_root) pairs."""
    override = os.environ.get("RUSTUP_DIST_SERVER")
    if override:
        return [(override, os.environ.get("RUSTUP_UPDATE_ROOT") or f"{override}/rustup")]
    return [
        ("https://rsproxy.cn", "https://rsproxy.cn/rustup"),
        ("https://mirrors.tuna.tsinghua.edu.cn/rustup",
         "https://mirrors.tuna.tsinghua.edu.cn/rustup/rustup"),
        ("https://static.rust-lang.org", "https://static.rust-lang.org/rustup"),
    ]


def ensure_rust() -> None:
    """Install a minimal Rust 1.98.1 toolchain inside the OpenI container.

    Mirrors the battle-tested bootstrap from AutoTavern train.py: python-only
    rustup-init download (images may lack curl), rotating domestic mirrors,
    one resume attempt per mirror, rsproxy crates registry.
    """
    import urllib.request

    cargo_home = Path(os.environ.get("CARGO_HOME", Path.home() / ".cargo"))
    os.environ["PATH"] = str(cargo_home / "bin") + os.pathsep + os.environ["PATH"]
    toolchain = os.environ.setdefault("RUSTUP_TOOLCHAIN", "1.98.1")
    need_min = tuple(int(p) for p in os.environ.get("RUST_MIN_VERSION", "1.85").split(".")[:2])
    have = None
    probe = shutil.which("rustc")
    if probe:
        try:
            out = subprocess.run([probe, "--version"], capture_output=True, text=True, check=False)
            m = re.search(r"rustc (\d+)\.(\d+)", out.stdout)
            if m:
                have = (int(m.group(1)), int(m.group(2)))
        except OSError:
            have = None
    if have is not None and have >= need_min and shutil.which("cargo"):
        subprocess.run(["rustc", "--version"], check=False)
        return
    if have is not None:
        log(f"system rustc {have[0]}.{have[1]} < required {need_min[0]}.{need_min[1]}; "
            f"installing {toolchain} via rustup")
    mirrors = _default_rust_mirrors()
    if shutil.which("rustup") is None:
        arch = {"x86_64": "x86_64", "aarch64": "aarch64"}.get(platform.machine())
        if platform.system() != "Linux" or arch is None:
            raise RuntimeError("automatic Rust installation requires Linux x86_64/aarch64")
        installer = Path("/tmp/rustup-init")
        for server, _ in mirrors:
            url = f"{server}/rustup/dist/{arch}-unknown-linux-gnu/rustup-init"
            try:
                log(f"downloading Rust installer: {url}")
                with urllib.request.urlopen(url, timeout=120) as response, installer.open("wb") as target:
                    shutil.copyfileobj(response, target)
                break
            except OSError as exc:
                log(f"installer download failed from {server}: {exc}")
                installer.unlink(missing_ok=True)
        else:
            raise RuntimeError("could not download the Rust installer from any mirror")
        installer.chmod(0o755)
        subprocess.run([str(installer), "-y", "--profile", "minimal",
                        "--default-toolchain", "none"], check=True)
    last_error = None
    for server, update_root in mirrors:
        os.environ["RUSTUP_DIST_SERVER"] = server
        os.environ["RUSTUP_UPDATE_ROOT"] = update_root
        for attempt in (1, 2):
            log(f"installing Rust {toolchain} via {server} (attempt {attempt})")
            try:
                subprocess.run(["rustup", "toolchain", "install", toolchain,
                                "--profile", "minimal"], check=True)
                last_error = None
                break
            except subprocess.CalledProcessError as exc:
                last_error = exc
        if last_error is None:
            break
    if last_error is not None:
        raise RuntimeError(f"could not install Rust toolchain {toolchain}")
    cargo_home.mkdir(parents=True, exist_ok=True)
    config = cargo_home / "config.toml"
    if not config.exists():
        config.write_text(
            '[source.crates-io]\nreplace-with = "rsproxy-sparse"\n'
            '[source.rsproxy-sparse]\nregistry = "sparse+https://rsproxy.cn/index/"\n'
            '[net]\nretry = 10\n[http]\ntimeout = 120\n', encoding="utf-8")
    subprocess.run(["rustc", "--version"], check=True)


def ensure_engine() -> None:
    """Import taverngym; build the bundled fork with maturin when missing/stale."""
    try:
        import taverngym  # noqa: F401
        log(f"engine already importable: {taverngym.__file__}")
        # The fork is self-contained; any preinstalled taverngym risks being the
        # wrong ruleset. Rebuild unless it reports the 37.2 fork fingerprint
        # (server_rules 37.0.3 = 37.2 preset config, obs2 = 4017 floats).
        if (getattr(taverngym, "OBS2_FLOATS", None) == 4017
                and taverngym.server_rules_version() == "37.0.3"):
            return
        log("preinstalled taverngym is not the 37.2 fork; rebuilding from bundled source")
    except ImportError:
        log("taverngym not installed; building bundled fork source")

    if not (ENGINE_SRC / "pyproject.toml").is_file():
        raise RuntimeError(f"bundled engine source missing: {ENGINE_SRC}")

    if os.environ.get("TAVERN_SKIP_RUST_BOOTSTRAP") != "1":
        ensure_rust()
    subprocess.run([sys.executable, "-m", "pip", "install", "maturin>=1.15,<2"],
                   check=True)
    # pip install straight from source (PEP 517, maturin backend).
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-build-isolation",
                    str(ENGINE_SRC)], check=True)
    import taverngym  # noqa: F401
    log(f"engine built+installed: {taverngym.__file__}")


def verify_engine() -> None:
    import numpy as np
    import taverngym
    game = taverngym.Game(1, json.dumps({"preset": "37.2"}))
    floats, cards = game.observe2(0)
    feat = np.frombuffer(floats, dtype="<f4")
    card = np.frombuffer(cards, dtype="<i4")
    assert feat.shape == (taverngym.OBS2_FLOATS,), f"obs2 floats {feat.shape} != {taverngym.OBS2_FLOATS}"
    assert card.shape == (taverngym.OBS2_CARDS,), f"obs2 cards {card.shape} != {taverngym.OBS2_CARDS}"
    mask = np.frombuffer(game.legal_mask(0), dtype=np.uint8).astype(bool)
    assert mask.shape == (taverngym.N_ACTIONS,), f"mask {mask.shape} != {taverngym.N_ACTIONS}"
    assert not mask[6], "37.2 preset: DarkGift action must be illegal at t0"
    view = json.loads(game.player_view(0))
    dg = (view.get("me") or {}).get("dark_gift") or {}
    if int(dg.get("max_uses") or 0) != 0:
        raise RuntimeError(f"37.2 preset: dark_gift max_uses={dg.get('max_uses')} != 0")
    log(f"engine OK: obs2={feat.shape}/{card.shape} actions={mask.shape} "
        f"dark_gift max_uses=0 legal={bool(mask[6])}")
    log(f"game_version={taverngym.game_version()} server_rules={taverngym.server_rules_version()}")


def main() -> None:
    data = os.environ.get("TAVERN_DATA_JSONL", "/data/dataset/firestone_372_library.jsonl")
    if not Path(data).is_file():
        fallback = HERE / "data" / "firestone_372_library.jsonl"
        if fallback.is_file():
            data = str(fallback)
    init = os.environ.get("TAVERN_INIT_CKPT") or ""
    if not init:
        cands = sorted((HERE / "warmstart").glob("*.pt")) if (HERE / "warmstart").is_dir() else []
        if not cands:
            cands = sorted(HERE.rglob("tavern_ppo_final.pt"))
        if not cands:
            raise RuntimeError("no warm-start checkpoint found (TAVERN_INIT_CKPT unset, none in package)")
        init = str(cands[0])
    out = os.environ.get("TAVERN_OUTPUT_DIR", "/output/league_372")
    Path(out).mkdir(parents=True, exist_ok=True)

    device = os.environ.get("TAVERN_LEAGUE_DEVICE", "accel")
    if device == "accel":
        try:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            device = "cpu"
    log(f"library={data} init={init} out={out} device={device}")

    ensure_engine()
    verify_engine()

    sys.path.insert(0, str(HERE))
    cmd = [sys.executable, "-u", str(HERE / "ppo_league.py"), "train",
           "--init", init, "--out", out,
           "--device", device, "--threads", os.environ.get("TAVERN_LEAGUE_THREADS", "8"),
           "--library", data,
           "--library-min-mix", os.environ.get("TAVERN_LIBRARY_MIN_MIX", "0.50")]
    # forward extra --key value args given to this entry (template parameters)
    forwarded = [a for a in sys.argv[1:]]
    cmd += forwarded
    log("running: " + " ".join(cmd))
    raise SystemExit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
