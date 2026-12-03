"""Minimal Kaggle 2x T4 launcher for LoopT4 (Inkling-2-Mini).

Usage on Kaggle:
  1. Settings -> Accelerator: GPU T4 x2, Internet: On
  2. (Optional) Add Kaggle secrets: HF_TOKEN, LLM_API_KEY, CLOUDFLARE_TUNNEL_TOKEN
  3. Paste and run this file in a notebook cell.
"""
import fnmatch
import glob
import os
import re
import secrets
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import zipfile
from collections import deque

os.environ["LLM_MODEL"] = "thinkingmachines/Inkling-2-Mini"
os.environ["LLM_LORA_REPO"] = "harness-hub/Inkling-2-Mini-pi-adapted"
os.environ["LLM_EFFORT"] = "high"
os.environ["LLM_LOOPT4_MAX_GEN"] = "32000"
os.environ["LLM_LOOPT4_DRAFT_N"] = "5"          # sweet spot for thinkingmachines/Inkling-2-Mini
os.environ["LLM_LOOPT4_DRAFT_MIN_P"] = "0.6"
os.environ["LLM_LOOPT4_CONCISE_TOOLS"] = "1"    # let pi's RL-trained tool pacing run unmodified
os.environ["LLM_TEMPERATURE"] = "0.2"

# ==============================================================================
# Configuration (edit here or override via environment variables)
# ==============================================================================
LOOPT4_REPO = os.environ.get("LLM_LOOPT4_REPO", "https://github.com/Neerajkk13/loopt4.git").strip()
LOOPT4_BRANCH = os.environ.get("LLM_LOOPT4_BRANCH", "").strip()
LOOPT4_DIR = os.environ.get("LLM_LOOPT4_DIR", "").strip()         # optional explicit dir or .zip
LOOPT4_REBUILD = os.environ.get("LLM_LOOPT4_REBUILD", "0").lower() in ("1", "true", "yes", "on")

MODEL = os.environ.get("LLM_MODEL", "nokeepai/Inkling-2-Mini-Unbound")
MODEL_REVISION = os.environ.get("LLM_MODEL_REVISION") or None
MAX_LEN = int(os.environ.get("LLM_MAX_LEN", "262144"))            # up to 327680 (328k) on 2x T4
CHUNK_SIZE = int(os.environ.get("LLM_LOOPT4_CHUNK_SIZE", "1024"))
DSPARK = os.environ.get("LLM_LOOPT4_DSPARK", "1").lower() in ("1", "true", "yes", "on")
DRAFT_N = int(os.environ.get("LLM_LOOPT4_DRAFT_N", "6"))
DRAFT_MIN_P = float(os.environ.get("LLM_LOOPT4_DRAFT_MIN_P", "0.6"))
LORA_REPO = os.environ.get("LLM_LORA_REPO", "").strip()
LORA_DIR = os.environ.get("LLM_LORA_DIR", "").strip()
LORA_SCALE = os.environ.get("LLM_LORA_SCALE", "1.0").strip()
MAX_GEN = int(os.environ.get("LLM_LOOPT4_MAX_GEN", "32000"))
LOG_INTERVAL = float(os.environ.get("LLM_LOOPT4_LOG_INTERVAL", "15"))
PREFIX_CACHE = os.environ.get("LLM_LOOPT4_PREFIX_CACHE", "1").lower() in ("1", "true", "yes", "on")
LOOP_GUARD = os.environ.get("LLM_LOOPT4_LOOP_GUARD", "1").lower() in ("1", "true", "yes", "on")
CONCISE_TOOLS = os.environ.get("LLM_LOOPT4_CONCISE_TOOLS", "1").lower() in ("1", "true", "yes", "on")
TEMPERATURE = os.environ.get("LLM_TEMPERATURE", "0.6")            # "0" for bit-exact greedy
TOP_P = os.environ.get("LLM_TOP_P", "0.95")
TOP_K = os.environ.get("LLM_TOP_K", "20")
MIN_P = os.environ.get("LLM_MIN_P", "0.05")
REPETITION_PENALTY = os.environ.get("LLM_REPETITION_PENALTY", "1.0")
PRESENCE_PENALTY = os.environ.get("LLM_PRESENCE_PENALTY", "0.0")
SEED = os.environ.get("LLM_SEED", "").strip()
THINKING = os.environ.get("LLM_THINKING", "on").lower()
EFFORT = os.environ.get("LLM_EFFORT", "high").lower()             # none|minimal|low|medium|high|xhigh|max

PORT = int(os.environ.get("LLM_PORT", "8000"))
TUNNEL_PROTOCOL = os.environ.get("LLM_TUNNEL_PROTOCOL", "http2").lower()
TUNNEL_URL = os.environ.get("LLM_TUNNEL_URL", "").strip().rstrip("/")
WORK_DIR = "/kaggle/working/loopt4"


# ==============================================================================
# Helpers
# ==============================================================================
def secret(name):
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret(name)
    except Exception:
        return os.environ.get(name)


def pump(stream, prefix, on_line=None):
    for line in stream:
        print(f"[{prefix}] {line.rstrip()}", flush=True)
        if on_line:
            on_line(line)


def sh(cmd):
    tail = deque(maxlen=40)
    proc = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout:
        text = line.rstrip()
        tail.append(text)
        print(f"[sh] {text}", flush=True)
    if proc.wait():
        print("\n=== FAILED COMMAND TAIL ===\n" + "\n".join(tail) + "\n===========================", flush=True)
        raise subprocess.CalledProcessError(proc.returncode, cmd)


def kill_stale():
    for pat in (["-f", "serve/server.py"], ["-x", "cloudflared"]):
        subprocess.run(["pkill", *pat], check=False)
    time.sleep(1.5)


def check_gpus():
    import torch
    n = torch.cuda.device_count()
    if n < 2:
        sys.exit(f"LoopT4 requires 2x T4 GPUs (found {n}). Set Accelerator -> GPU T4 x2.")
    if not torch.cuda.can_device_access_peer(0, 1):
        sys.exit(
            "GPU P2P is disabled on this host (can_device_access_peer(0, 1) == False). "
            "Stop and restart the session to get a P2P-enabled T4x2 node."
        )
    print(f"GPUs ready: 2x {torch.cuda.get_device_name(0)} (P2P enabled)", flush=True)


# ==============================================================================
# Stage LoopT4 (working -> tmp -> input dataset -> git clone) & build sm_75 .so
# ==============================================================================
def is_loopt4_dir(d):
    return (
        os.path.isdir(d)
        and os.path.isfile(os.path.join(d, "setup.py"))
        and os.path.isfile(os.path.join(d, "python", "tp2_engine.py"))
        and os.path.isfile(os.path.join(d, "serve", "server.py"))
    )


def copy_tree(src_dir, dst_dir=WORK_DIR):
    if os.path.abspath(src_dir) == os.path.abspath(dst_dir):
        return dst_dir
    shutil.rmtree(dst_dir, ignore_errors=True)
    shutil.copytree(src_dir, dst_dir, ignore=shutil.ignore_patterns("build", "__pycache__", ".git"))
    return dst_dir


def extract_zip(zip_path):
    with tempfile.TemporaryDirectory() as tmpd:
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(tmpd)
        for setup in glob.glob(f"{tmpd}/**/setup.py", recursive=True):
            d = os.path.dirname(setup)
            if is_loopt4_dir(d):
                return copy_tree(d)
    sys.exit(f"Zip {zip_path!r} does not contain setup.py + python/tp2_engine.py + serve/server.py.")


def clone_repo():
    if not LOOPT4_REPO:
        sys.exit("Set LLM_LOOPT4_REPO or attach a loopt4 dataset.")
    branch_flag = f"--branch {shlex.quote(LOOPT4_BRANCH)}" if LOOPT4_BRANCH else ""
    with tempfile.TemporaryDirectory() as tmpd:
        clone_dir = os.path.join(tmpd, "repo")
        print(f"Cloning LoopT4 from {LOOPT4_REPO}" + (f" ({LOOPT4_BRANCH})" if LOOPT4_BRANCH else "") + " ...", flush=True)
        sh(f"git clone --depth 1 {branch_flag} {shlex.quote(LOOPT4_REPO)} {shlex.quote(clone_dir)}")
        if is_loopt4_dir(clone_dir):
            return copy_tree(clone_dir)
        for setup in glob.glob(f"{clone_dir}/**/setup.py", recursive=True):
            d = os.path.dirname(setup)
            if is_loopt4_dir(d):
                return copy_tree(d)
    sys.exit(f"Git repo {LOOPT4_REPO!r} does not contain setup.py + python/tp2_engine.py + serve/server.py.")


def stage_loopt4():
    if LOOPT4_DIR:
        if is_loopt4_dir(LOOPT4_DIR):
            print(f"Using LoopT4 from LLM_LOOPT4_DIR: {LOOPT4_DIR}", flush=True)
            return copy_tree(LOOPT4_DIR)
        if os.path.isfile(LOOPT4_DIR) and LOOPT4_DIR.endswith(".zip"):
            print(f"Using LoopT4 zip: {LOOPT4_DIR}", flush=True)
            return extract_zip(LOOPT4_DIR)
        sys.exit(f"LLM_LOOPT4_DIR={LOOPT4_DIR!r} is not a valid loopt4 directory or .zip.")

    if LOOPT4_REBUILD and LOOPT4_REPO:
        return clone_repo()

    for direct in (WORK_DIR, "/tmp/loopt4"):
        if is_loopt4_dir(direct):
            print(f"Reusing LoopT4 dir: {direct}", flush=True)
            return direct

    for base in ("/kaggle/working", "/kaggle/input", "/tmp"):
        if not os.path.exists(base):
            continue
        for setup in sorted(glob.glob(f"{base}/**/setup.py", recursive=True)):
            d = os.path.dirname(setup)
            if is_loopt4_dir(d):
                print(f"Staging LoopT4 from dir: {d}", flush=True)
                return copy_tree(d)
        for zp in sorted(glob.glob(f"{base}/**/*.zip", recursive=True), reverse=True):
            if "loopt4" not in os.path.basename(zp).lower():
                continue
            try:
                with zipfile.ZipFile(zp) as zf:
                    names = zf.namelist()
                    if any(n.endswith("serve/server.py") for n in names) and any(n.endswith("setup.py") for n in names):
                        print(f"Staging LoopT4 from zip: {zp}", flush=True)
                        return extract_zip(zp)
            except zipfile.BadZipFile:
                pass

    return clone_repo()


def ensure_extension_built(lt_dir):
    env = os.environ.copy()
    env.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    env["MAX_JOBS"] = "1"
    env["TORCH_CUDA_ARCH_LIST"] = "7.5"
    env["PYTHONPATH"] = lt_dir + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")

    def can_import():
        return subprocess.run(
            [sys.executable, "-c", "import loopt4_ext"], cwd=lt_dir, env=env, capture_output=True
        ).returncode == 0

    if not LOOPT4_REBUILD:
        if glob.glob(f"{lt_dir}/loopt4_ext*.so") and can_import():
            print("Reusing prebuilt loopt4_ext .so.", flush=True)
            return
        for base in ("/kaggle/working", "/kaggle/input", "/tmp"):
            if not os.path.exists(base):
                continue
            for so in glob.glob(f"{base}/**/loopt4_ext*.so", recursive=True):
                dst = os.path.join(lt_dir, os.path.basename(so))
                if os.path.abspath(so) != os.path.abspath(dst):
                    shutil.copy2(so, dst)
                if can_import():
                    print(f"Reusing prebuilt .so from {so}", flush=True)
                    return

    print("Building loopt4_ext serially for T4 (sm_75) ...", flush=True)
    subprocess.run([sys.executable, "setup.py", "build_ext", "--inplace"], cwd=lt_dir, env=env, check=True)


# ==============================================================================
# Model Download & Cloudflare Tunnel
# ==============================================================================
def download_model(hf_token):
    from huggingface_hub import HfApi, snapshot_download
    allow = ["*.safetensors", "*.json", "*.jinja"]
    local_dir = os.environ.get("LLM_MODEL_DIR") or f"/tmp/{re.sub(r'[^A-Za-z0-9._-]+', '_', MODEL)}"
    os.makedirs(local_dir, exist_ok=True)
    info = HfApi().model_info(MODEL, revision=MODEL_REVISION, files_metadata=True, token=hf_token)
    need = sum(s.size or 0 for s in info.siblings if any(fnmatch.fnmatch(s.rfilename, p) for p in allow))
    free = shutil.disk_usage(local_dir).free
    print(f"Downloading {MODEL}: {need / 1e9:.1f} GB needed, {free / 1e9:.1f} GB free under {local_dir}.", flush=True)
    return snapshot_download(
        MODEL, revision=MODEL_REVISION, token=hf_token, allow_patterns=allow, local_dir=local_dir, max_workers=8
    )


def ensure_cloudflared():
    if os.path.exists("/tmp/cloudflared"):
        return
    sh(
        "wget -nv https://github.com/cloudflare/cloudflared/releases/latest/download/"
        "cloudflared-linux-amd64 -O /tmp/cloudflared && chmod +x /tmp/cloudflared"
    )


def start_tunnel(tunnel_token, state, tunnel_ready):
    args = ["/tmp/cloudflared", "tunnel", *(["--protocol", TUNNEL_PROTOCOL] if TUNNEL_PROTOCOL else [])]
    args += ["run", "--token", tunnel_token] if tunnel_token else ["--url", f"http://localhost:{PORT}"]

    def on_line(line):
        if tunnel_token and re.search(r"registered tunnel connection|connection .+ registered", line, re.I):
            tunnel_ready.set()
            return
        m = re.search(r"https://[\w-]+\.trycloudflare\.com", line)
        if not tunnel_token and m and not state["url"]:
            state["url"] = m.group(0)
            tunnel_ready.set()

    proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    threading.Thread(target=pump, daemon=True, args=(proc.stdout, "tunnel", on_line)).start()
    return proc


def probe_http_ready(api_key, server_ready, server):
    headers = {"Authorization": f"Bearer {api_key}"}
    while not server_ready.is_set() and server.poll() is None:
        try:
            req = urllib.request.Request(f"http://127.0.0.1:{PORT}/health", headers=headers)
            with urllib.request.urlopen(req, timeout=2) as resp:
                if resp.status == 200:
                    server_ready.set()
                    return
        except Exception:
            pass
        time.sleep(2)


# ==============================================================================
# Main
# ==============================================================================
def main():
    kill_stale()
    check_gpus()

    api_key = secret("LLM_API_KEY") or f"sk-loopt4-{secrets.token_hex(16)}"
    hf_token = secret("HF_TOKEN")
    tunnel_token = secret("CLOUDFLARE_TUNNEL_TOKEN")
    if bool(tunnel_token) != bool(TUNNEL_URL):
        sys.exit("Set both CLOUDFLARE_TUNNEL_TOKEN and LLM_TUNNEL_URL, or leave both unset for a quick tunnel.")

    lt_dir = stage_loopt4()
    ensure_extension_built(lt_dir)
    ensure_cloudflared()
    model_dir = download_model(hf_token)

    _lora_dir = LORA_DIR
    if LORA_REPO and not _lora_dir:
        from huggingface_hub import snapshot_download as _lora_snap_dl
        _lora_dir = "/tmp/" + LORA_REPO.replace("/", "_")
        _lora_snap_dl(
            repo_id=LORA_REPO,
            local_dir=_lora_dir,
            allow_patterns=["adapter_config.json", "adapter_model.safetensors"],
            token=os.environ.get("HF_TOKEN") or None,
        )
        print(f"[lora] Ready: {LORA_REPO} -> {_lora_dir}", flush=True)
    cmd = [
        sys.executable, "-u", os.path.join(lt_dir, "serve", "server.py"),
        "--loopt4-dir", lt_dir,
        "--model-dir", model_dir,
        "--model-id", MODEL,
        "--host", "127.0.0.1",
        "--port", str(PORT),
        "--api-key", api_key,
        "--max-len", str(MAX_LEN),
        "--chunk-size", str(CHUNK_SIZE),
        "--draft-n", str(DRAFT_N),
        "--draft-min-p", str(DRAFT_MIN_P),
        *(["--lora-dir", _lora_dir, "--lora-scale", str(LORA_SCALE)] if _lora_dir else []),
        "--max-gen", str(MAX_GEN),
        "--temperature", str(TEMPERATURE),
        "--top-p", str(TOP_P),
        "--top-k", str(TOP_K),
        "--min-p", str(MIN_P),
        "--repetition-penalty", str(REPETITION_PENALTY),
        "--presence-penalty", str(PRESENCE_PENALTY),
        "--thinking", THINKING or "on",
        "--log-interval", str(LOG_INTERVAL),
        "--prefix-cache" if PREFIX_CACHE else "--no-prefix-cache",
        "--loop-guard" if LOOP_GUARD else "--no-loop-guard",
        "--concise-tools" if CONCISE_TOOLS else "--no-concise-tools",
    ]
    if SEED:
        cmd += ["--seed", SEED]
    if EFFORT:
        cmd += ["--effort", EFFORT]
    if DSPARK:
        cmd.append("--dspark")

    env = dict(os.environ, PYTHONUNBUFFERED="1")
    env.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    env["PYTHONPATH"] = lt_dir + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    if hf_token:
        env["HF_TOKEN"] = hf_token

    print("Starting LoopT4:", " ".join("***" if c == api_key else c for c in cmd), flush=True)
    server_ready, tunnel_ready = threading.Event(), threading.Event()
    errors = []

    def watch_server(line):
        if "loopt4 ready: http://" in line:
            server_ready.set()
            errors.clear()
        elif not server_ready.is_set() and re.search(r"error|traceback|out of memory|exception", line, re.I):
            errors.append(line.rstrip())

    server = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    threading.Thread(target=pump, daemon=True, args=(server.stdout, "server", watch_server)).start()
    threading.Thread(target=probe_http_ready, daemon=True, args=(api_key, server_ready, server)).start()

    state = {"url": TUNNEL_URL or None}
    tunnel_retries, max_retries = 0, (0 if tunnel_token else 5)
    tunnel = start_tunnel(tunnel_token, state, tunnel_ready)

    while not (server_ready.is_set() and tunnel_ready.is_set()):
        if server.poll() is not None:
            time.sleep(1)
            print("\n=== SERVER ERRORS ===\n" + "\n".join(errors[:25]) + "\n=====================", flush=True)
            sys.exit(f"LoopT4 server exited with code {server.returncode}.")
        if tunnel.poll() is not None:
            if tunnel_retries < max_retries:
                tunnel_retries += 1
                wait_s = 5 * tunnel_retries
                print(f"[tunnel] quick tunnel exited (likely 429); retrying {tunnel_retries}/{max_retries} in {wait_s}s ...", flush=True)
                time.sleep(wait_s)
                tunnel = start_tunnel(tunnel_token, state, tunnel_ready)
                continue
            sys.exit(
                "cloudflared exited (anonymous quick tunnels are often 429 rate-limited on shared Kaggle IPs). "
                "Set Kaggle secret CLOUDFLARE_TUNNEL_TOKEN + LLM_TUNNEL_URL for a free named tunnel."
            )
        time.sleep(2)

    print("\n=== COPY THESE TO YOUR CLIENT ===")
    print(f"OPENAI_BASE_URL={state['url']}/v1")
    print(f"OPENAI_API_KEY={api_key}")
    print(f"OPENAI_MODEL={MODEL}")
    print("--- Anthropic-compatible (Claude Code, Cline, Anthropic SDK) ---")
    print(f"ANTHROPIC_BASE_URL={state['url']}")
    print(f"ANTHROPIC_API_KEY={api_key}")
    print(f"ANTHROPIC_MODEL={MODEL}")
    print("=================================\n", flush=True)

    while server.poll() is None:
        if tunnel.poll() is not None:
            sys.exit(f"cloudflared exited with code {tunnel.returncode}.")
        time.sleep(10)
    sys.exit(f"LoopT4 server exited with code {server.returncode}.")


if __name__ == "__main__":
    try:
        main()
    finally:
        kill_stale()
