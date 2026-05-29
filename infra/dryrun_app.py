"""Minimal Modal app — verifies deploy + spawn + return-value flow at $0.

Use:
    modal run -m infra.dryrun_app::ping

Image is the slim Debian base — no torch, no big deps. Build takes seconds.
"""

import modal

app = modal.App("ntm-dryrun")

image = modal.Image.debian_slim(python_version="3.11").pip_install("modal")


@app.function(image=image, cpu=0.25, timeout=60)
def ping(name: str = "world") -> dict:
    """Tiny CPU function that touches modal.Dict so we verify cross-process
    state works as advertised."""
    import time
    import modal as _modal
    d = _modal.Dict.from_name("ntm-dryrun-state", create_if_missing=True)
    key = f"ping:{int(time.time() * 1000)}"
    d[key] = {"name": name, "ts": time.time()}
    val = d[key]
    return {"ok": True, "wrote_key": key, "read_back": val}


@app.local_entrypoint()
def main(name: str = "world"):
    """Run as: modal run -m infra.dryrun_app -- --name foo"""
    out = ping.remote(name)
    print(f"[dryrun] result: {out}")
