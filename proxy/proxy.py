import argparse
import os
import re
import sys
import time
import json
import yaml
import logging
import subprocess
import threading
import urllib.request
import urllib.error
from concurrent.futures import ThreadPoolExecutor, as_completed

from token_passthrough import (
    OWUI_IMAGE_MODELS, OWUI_IMAGE_PROVIDER, PASSTHROUGH_ENDPOINTS, PLACEHOLDER_KEY,
)

# --- Logging Configuration ---
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger("orchestrator")

# Caches for pulled models
PULLED_MODELS_CACHE = set()
PENDING_PULLS = set()
PENDING_PULLS_LOCK = threading.Lock()

# Persistent tracking of submitted jobs across all cycles: {job_id: {"job_name": str, "submitted_at": float}}
SUBMITTED_JOBS = {}
SUBMITTED_JOBS_LOCK = threading.Lock()

# Hard-coded, always-on OpenAI-compatible endpoints that are NOT managed by Slurm.
# Each endpoint's model list is discovered from its /models route and merged into
# the routing table on every orchestration cycle, so they survive the dynamic
# rewrite of dynamic_litellm_config.yaml.
STATIC_ENDPOINTS = [
    {
        # Kokoro TTS (OpenAI-compatible /v1/audio/speech)
        "name": "kokoro",
        "api_base": "https://tts-kokoro.hpc.fau.edu/v1",
        "api_key": "dummy-key",
        "model_info": {"mode": "audio_speech"},
    },
]
STATIC_REFRESH_SEC = 60

# {api_base: {"fetched_at": float, "models": [model_id, ...]}}
_STATIC_MODEL_CACHE = {}


def _fetch_endpoint_models(endpoint):
    """Returns the model ids an endpoint advertises, cached; keeps last good list on failure."""
    api_base = endpoint["api_base"].rstrip("/")
    cached = _STATIC_MODEL_CACHE.get(api_base)
    if cached and time.time() - cached["fetched_at"] < STATIC_REFRESH_SEC:
        return cached["models"]
    try:
        req = urllib.request.Request(
            f"{api_base}/models",
            headers={"Authorization": f"Bearer {endpoint.get('api_key', 'dummy-key')}"},
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode())
        models = sorted({m["id"] for m in data.get("data", []) if m.get("id")})
        if cached is None or cached["models"] != models:
            logger.info(f"🌐 Static endpoint '{endpoint['name']}' offers: {models}")
        _STATIC_MODEL_CACHE[api_base] = {"fetched_at": time.time(), "models": models}
        return models
    except Exception as e:
        logger.warning(f"⚠️ Could not list models for static endpoint '{endpoint['name']}' ({api_base}): {e}")
        return cached["models"] if cached else []


def get_static_models():
    """Builds LiteLLM model entries for every model offered by the hard-coded endpoints."""
    entries = []
    for endpoint in STATIC_ENDPOINTS:
        for model_id in _fetch_endpoint_models(endpoint):
            entry = {
                "model_name": model_id,
                "litellm_params": {
                    "model": f"openai/{model_id}",
                    "api_base": endpoint["api_base"],
                    "api_key": endpoint.get("api_key", "dummy-key"),
                },
            }
            if endpoint.get("model_info"):
                entry["model_info"] = dict(endpoint["model_info"])
            entries.append(entry)
    return entries + get_passthrough_models()


def get_passthrough_models():
    """Wildcard routes for endpoints that use the caller's own token (see token_passthrough.py).

    Their model lists can't be discovered without a token, so "<prefix>/<model>" is
    forwarded as "<model>". The placeholder key is always replaced by the caller's
    token in the pre-call hook, or the request is rejected.

    The wildcard uses custom_openai (OpenAI-compatible, but with no built-in model
    catalog): with openai/*, LiteLLM's /v1/models fills the wildcard with its own
    list of OpenAI model names, none of which exist upstream.
    """
    endpoints = {ep["name"]: ep for ep in PASSTHROUGH_ENDPOINTS}
    entries = [
        {
            "model_name": f"{ep['prefix']}/*",
            "litellm_params": {
                "model": "custom_openai/*",
                "api_base": ep["api_base"],
                "api_key": PLACEHOLDER_KEY,
            },
        }
        for ep in PASSTHROUGH_ENDPOINTS
    ]
    for img in OWUI_IMAGE_MODELS:
        ep = endpoints[img["endpoint"]]
        entries.append({
            "model_name": f"{ep['prefix']}/{img['name']}",
            "litellm_params": {
                "model": f"{OWUI_IMAGE_PROVIDER}/{img['name']}",
                "api_base": ep["api_base"],
                "api_key": PLACEHOLDER_KEY,
            },
            "model_info": {"mode": "image_generation"},
        })
    return entries


# Settings LiteLLM reads once at boot; kept in every rewrite of the dynamic config.
LITELLM_SETTINGS = {
    "callbacks": ["token_passthrough.proxy_handler_instance"],
    "custom_provider_map": [
        {"provider": OWUI_IMAGE_PROVIDER, "custom_handler": "token_passthrough.image_handler_instance"},
    ],
}

IMAGE_KEYWORDS = ("sdxl", "stable-diffusion", "flux", "dall-e", "midjourney", "imagen", "cascade", "diffusers", "sd3")


def parse_bool(val, default=False):
    """Safely converts string, bool, or int representations to a true boolean."""
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return val != 0
    return str(val).strip().lower() in ("true", "1", "yes", "on", "t")


def check_should_skip_pull(job_spec, global_no_pull=False):
    """Checks all possible YAML keys and CLI overrides for disabling model pulls."""
    if global_no_pull:
        return True

    no_pull_val = job_spec.get("no_pull", job_spec.get("no-pull", None))
    if no_pull_val is not None:
        if parse_bool(no_pull_val, default=False):
            return True

    pull_val = job_spec.get("pull_models", job_spec.get("pull-models", job_spec.get("pull", None)))
    if pull_val is not None:
        if not parse_bool(pull_val, default=True):
            return True

    return False


def get_api_base_url(node_name, port, job_spec):
    """
    Determines the appropriate api_base for LiteLLM based on backend type or explicit config.
    - Ollama default: http://host:port
    - LocalAI / OpenAI default: http://host:port/v1
    - Custom base_path override supported via YAML.
    """
    backend = str(job_spec.get("backend", "ollama")).strip().lower()
    custom_base_path = job_spec.get("base_path", job_spec.get("api_base_path", None))

    if custom_base_path is not None:
        base_path = str(custom_base_path).strip()
        if base_path and not base_path.startswith("/"):
            base_path = "/" + base_path
        return f"http://{node_name}:{port}{base_path}"

    if backend in ("localai", "openai", "v1"):
        return f"http://{node_name}:{port}/v1"
    else:
        # Default for ollama
        return f"http://{node_name}:{port}"


def parse_cli_args():
    """Parses command-line arguments for custom configuration."""
    parser = argparse.ArgumentParser(
        description="Slurm LiteLLM Local Orchestrator & Proxy."
    )
    parser.add_argument(
        "-p", "--port",
        type=int,
        default=8000,
        help="Port for LiteLLM Gateway Server"
    )
    parser.add_argument(
        "-c", "--config",
        type=str,
        default="jobs_config.yaml",
        help="Path to jobs configuration YAML file"
    )
    parser.add_argument(
        "--no-pull",
        action="store_true",
        help="Globally disable model pulling across all clusters/jobs"
    )
    return parser.parse_args()


def load_config(config_path):
    """Loads configuration from YAML file."""
    if not os.path.exists(config_path):
        logger.warning(f"Configuration file '{config_path}' not found.")
        return {"jobs": []}
    try:
        with open(config_path, "r") as f:
            return yaml.safe_load(f) or {"jobs": []}
    except Exception as e:
        logger.error(f"Error loading config '{config_path}': {e}")
        return {"jobs": []}


def get_user_slurm_jobs():
    """Queries squeue using pipe delimiters to safely extract Job ID, Name, State, and Node."""
    try:
        cmd = ["squeue", "--me", "-h", "-o", "%i|%j|%t|%N"]
        result = subprocess.run(cmd, capture_output=True, text=True)

        if result.returncode != 0:
            logger.error(f"❌ squeue query failed with exit code {result.returncode}: {result.stderr.strip()}")
            return None  # Return None to signal an error rather than empty list

        output = result.stdout.strip()
        if not output:
            return []

        jobs = []
        for line in output.split('\n'):
            line = line.strip()
            if not line:
                continue
            parts = line.split('|')
            if len(parts) >= 4:
                jobs.append({
                    "job_id": parts[0].strip(),
                    "name": parts[1].strip(),
                    "state": parts[2].strip(),
                    "node": parts[3].strip() if parts[3].strip() not in ("(null)", "N/A", "") else None
                })
        return jobs
    except Exception as e:
        logger.error(f"Error querying squeue: {e}")
        return None  # Return None so orchestrator skips reconciliation


def format_slurm_time(days=0, hours=0, minutes=0):
    """Convert days/hours/minutes into Slurm's --time format.

    IMPORTANT (Slurm gotcha): the meaning of a value depends on the NUMBER OF
    COLONS, not its magnitude:
        N            -> minutes
        MM:SS        -> minutes:seconds   (a SINGLE colon is minutes, NOT hours!)
        HH:MM:SS     -> hours:minutes:seconds
        DD-HH:MM:SS  -> days-hours:minutes:seconds

    A bare "H:MM" like "4:00" is therefore read as *4 minutes*, which is why a
    job configured for hours was dying after minutes. To express HOURS we must
    always emit the two-colon form (HH:MM:SS), and DD-HH:MM:SS when days are set.
    """
    try:
        d = int(days or 0)
        h = int(hours or 0)
        m = int(minutes or 0)

        if d == 0 and h == 0 and m == 0:
            return None

        total_minutes = d * 24 * 60 + h * 60 + m
        # Normalize into days / hours (0-23) / minutes.
        dd, rem = divmod(total_minutes, 1440)   # days, leftover minutes
        hh, mm = divmod(rem, 60)                # hours, minutes

        if dd > 0:
            return f"{dd}-{hh:02d}:{mm:02d}:00"     # DD-HH:MM:SS
        elif hh > 0:
            return f"{hh:02d}:{mm:02d}:00"          # HH:MM:SS (NOT MM:SS!)
        else:
            # Pure minutes (< 60): a bare number is unambiguously minutes.
            return str(total_minutes)
    except (TypeError, ValueError):
        logger.warning("Invalid duration configuration; ignoring time limit.")
        return None


def launch_slurm_job(job_name, gres=None, mem=None, exclusive=False, partition=None, time_limit=None, script_path="sbatch.sh"):
    """Submits a new job to Slurm with optional resource configuration flags."""
    cmd = ["sbatch", f"--job-name={job_name}"]
    if partition:
        cmd.append(f"--partition={partition}")
    if time_limit:
        cmd.append(f"--time={time_limit}")
    if gres:
        cmd.append(f"--gres={gres}")
    if mem:
        cmd.append(f"--mem={mem}")
    if exclusive:
        cmd.append("--exclusive")

    cmd.append(script_path)

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        logger.error(f"Failed to submit Slurm job '{job_name}': {result.stderr.strip()}")
        return None

    match = re.search(r"\d+", result.stdout)
    if match:
        job_id = match.group(0)
        logger.info(f"🚀 Successfully submitted Slurm job '{job_name}' with ID: {job_id} using {script_path}")
        return job_id
    return None


def _async_pull_model(raw_base_endpoint, model, job_name, node_name, cache_key):
    """Runs in a background thread to pull models asynchronously for Ollama endpoints."""
    start_time = time.time()
    try:
        logger.info(f"📥 [Pull Started] Pulling '{model}' on cluster '{job_name}' ({node_name})")
        pull_url = f"{raw_base_endpoint}/api/pull"
        payload = json.dumps({"model": model, "stream": False}).encode("utf-8")
        req = urllib.request.Request(pull_url, data=payload, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as response:
            duration = time.time() - start_time
            if response.status == 200:
                logger.info(f"✅ [Pull Completed] Successfully pulled '{model}' on cluster '{job_name}' in {duration:.2f}s")
                PULLED_MODELS_CACHE.add(cache_key)
    except Exception as e:
        logger.error(f"❌ [Pull Failed] Failed to pull '{model}' on '{job_name}': {e}")
    finally:
        with PENDING_PULLS_LOCK:
            PENDING_PULLS.discard(cache_key)


def get_model_name(model_spec):
    """
    Normalizes a model specification to its model-name string.

    A model spec may be either:
      - a plain string (the model name), or
      - a dict with a 'name' (or 'model') key.

    Returns the stripped model-name string (empty string if unresolvable).
    """
    if isinstance(model_spec, dict):
        return str(model_spec.get("name", model_spec.get("model", ""))).strip()
    return str(model_spec).strip()


def build_model_entry(model_spec, job_spec, litellm_api_base, backend):
    """
    Builds a single LiteLLM route entry, honoring optional per-model options.

    model_spec may be either:
      - a plain string (the model name), or
      - a dict with a 'name' (or 'model') key plus optional per-model overrides.

    Supported per-model options (fall back to job-level defaults when omitted):
      - name / model              : the model identifier (required for dict form)
      - max_parallel_requests
      - tool_choice
      - drop_params
      - api_key
      - any additional keys are forwarded verbatim into litellm_params
        (e.g. timeout, max_retries, temperature, context_window, ...)

    Returns the model_entry dict, or None if the spec is invalid.
    """
    per_model = {}
    if isinstance(model_spec, dict):
        model = model_spec.get("name", model_spec.get("model"))
        if model is None:
            logger.warning(f"⚠️ Model spec missing 'name': {model_spec}. Skipping.")
            return None
        # Collect per-model overrides (everything except the name aliases)
        per_model = {k: v for k, v in model_spec.items() if k not in ("name", "model")}
    else:
        model = model_spec

    model = str(model).strip()
    if not model:
        logger.warning(f"⚠️ Empty model spec: {model_spec}. Skipping.")
        return None

    # Determine LiteLLM model type prefix
    if backend in ("localai", "openai"):
        llm_type = "openai"
    else:
        llm_type = "ollama_chat" if "embed" not in model else "ollama"

    # Job-level defaults
    default_drop_params = parse_bool(job_spec.get("drop_params", True))
    default_max_parallel = job_spec.get("max_parallel_requests", 5)
    default_tool_choice = job_spec.get("tool_choice", "none")
    default_api_key = job_spec.get("api_key", "dummy-key")

    litellm_params = {
        "model": f"{llm_type}/{model}",
        "api_base": litellm_api_base,
        "drop_params": parse_bool(per_model.get("drop_params", default_drop_params)),
        "api_key": per_model.get("api_key", default_api_key),
        "max_parallel_requests": per_model.get("max_parallel_requests", default_max_parallel),
        "tool_choice": per_model.get("tool_choice", default_tool_choice),
    }

    # Forward any additional per-model keys verbatim into litellm_params
    reserved = {"name", "model", "drop_params", "api_key", "max_parallel_requests", "tool_choice"}
    for key, value in per_model.items():
        if key not in reserved:
            litellm_params[key] = value

    model_entry = {
        "model_name": model,
        "litellm_params": litellm_params,
    }

    # Build model_info block (team_id / mode)
    model_info = {}
    team_id = job_spec.get("team_id", None)
    if team_id:
        model_info["team_id"] = team_id

    explicit_mode = job_spec.get("mode", None)
    # Per-model mode override takes precedence over the job-level mode
    if "mode" in per_model and per_model["mode"] is not None:
        model_info["mode"] = per_model["mode"]
    elif explicit_mode:
        model_info["mode"] = explicit_mode
    elif any(k in model.lower() for k in IMAGE_KEYWORDS):
        model_info["mode"] = "image_generation"

    if model_info:
        model_entry["model_info"] = model_info

    return model_entry


def process_single_cluster(job_spec, all_slurm_jobs, global_no_pull=False):
    """Non-blocking check for cluster jobs matching job_spec."""
    if all_slurm_jobs is None:
        logger.warning(f"Skipping cluster reconciliation for '{job_spec.get('job_name')}' due to squeue error.")
        return []

    job_name = job_spec["job_name"]
    models = job_spec["models"]
    target_count = job_spec.get("num_jobs", job_spec.get("count", 1))
    gres = job_spec.get("gres", None)
    mem = job_spec.get("mem", job_spec.get("memory", None))
    partition = job_spec.get("partition", None)

    # Duration in days/hours/minutes -> Slurm --time (DD-HH:MM).
    duration_cfg = job_spec.get("duration", None)
    time_limit = None
    if isinstance(duration_cfg, dict):
        time_limit = format_slurm_time(
            days=duration_cfg.get("days"),
            hours=duration_cfg.get("hours"),
            minutes=duration_cfg.get("minutes"),
        )
    elif duration_cfg:  # allow a raw string like "1-06:30"
        time_limit = str(duration_cfg).strip()

    exclusive = parse_bool(job_spec.get("exclusive", False))
    team_id = job_spec.get("team_id", None)
    backend = str(job_spec.get("backend", "ollama")).strip().lower()

    # Read explicit mode if provided in job_spec
    explicit_mode = job_spec.get("mode", None)

    # Robust Bool/Key Parsing
    should_skip_pull = check_should_skip_pull(job_spec, global_no_pull)

    script_path = job_spec.get("sbatch_file", job_spec.get("script", "sbatch.sh"))

    # Match active Slurm jobs for this cluster specification
    matching_slurm_jobs = [j for j in all_slurm_jobs if j["name"] == job_name]
    squeue_job_ids = {j["job_id"] for j in matching_slurm_jobs}

    # Reconcile submitted registry against active squeue IDs
    with SUBMITTED_JOBS_LOCK:
        pending_in_flight = sum(
            1 for j_id, info in SUBMITTED_JOBS.items()
            if info["job_name"] == job_name and j_id not in squeue_job_ids
        )

    current_active_count = len(matching_slurm_jobs)
    effective_count = current_active_count + pending_in_flight

    if effective_count < target_count:
        needed = target_count - effective_count
        logger.info(
            f"🔍 Cluster '{job_name}': {current_active_count} active in squeue + "
            f"{pending_in_flight} submitted in-flight (Target: {target_count}). Submitting {needed} new job(s)..."
        )
        for _ in range(needed):
            new_job_id = launch_slurm_job(job_name, gres=gres, mem=mem, exclusive=exclusive, partition=partition, time_limit=time_limit, script_path=script_path)
            if new_job_id:
                with SUBMITTED_JOBS_LOCK:
                    SUBMITTED_JOBS[new_job_id] = {
                        "job_name": job_name,
                        "submitted_at": time.time()
                    }

    job_models = []
    for job in matching_slurm_jobs:
        job_id = job["job_id"]
        state = job["state"]
        node_name = job["node"]

        if state != "R" or not node_name or "CONFIGURING" in node_name:
            logger.info(f"⏳ Cluster '{job_name}' (Job ID: {job_id}) state is '{state}'. Waiting for execution node...")
            continue

        port = 11000 + (int(job_id) % 10000)

        # Determine specific api_base endpoint for LiteLLM router based on job config
        litellm_api_base = get_api_base_url(node_name, port, job_spec)
        raw_base_endpoint = f"http://{node_name}:{port}"

        # Async model downloads (Ollama API only)
        if backend == "ollama" and not should_skip_pull:
            for model_spec in models:
                model = get_model_name(model_spec)
                if not model:
                    continue
                cache_key = f"{raw_base_endpoint}/{model}"
                if cache_key not in PULLED_MODELS_CACHE:
                    with PENDING_PULLS_LOCK:
                        if cache_key not in PENDING_PULLS:
                            PENDING_PULLS.add(cache_key)
                            pull_thread = threading.Thread(
                                target=_async_pull_model,
                                args=(raw_base_endpoint, model, job_name, node_name, cache_key),
                                daemon=True
                            )
                            pull_thread.start()
        elif should_skip_pull:
            logger.info(f"⏭️ [No-Pull Active] Skipping model pull for cluster '{job_name}' on {node_name}:{port}")

        # Build active route entries for LiteLLM
        for model_spec in models:
            model_entry = build_model_entry(
                model_spec, job_spec, litellm_api_base, backend
            )
            if model_entry:
                job_models.append(model_entry)

    return job_models


def start_litellm_proxy(config_filename, port=8000):
    """Launches the LiteLLM Gateway Server in a background thread."""
    from litellm.proxy.proxy_cli import run_server

    logger.info(f"🚀 LiteLLM Router Proxy is booting on http://0.0.0.0:{port}")
    cli_args = [
        "--config", config_filename,
        "--host", "0.0.0.0",
        "--port", str(port)
    ]
    run_server(cli_args, standalone_mode=False)


def main():
    args = parse_cli_args()  # Defined safely at entrypoint
    config_filename = "dynamic_litellm_config.yaml"

    if args.no_pull:
        logger.info("🚫 Global --no-pull flag active: Skipping model pulls across all jobs.")

    # Always rewrite at boot so LiteLLM loads the current litellm_settings (callbacks).
    with open(config_filename, "w") as f:
        yaml.dump({"model_list": get_static_models(), "litellm_settings": LITELLM_SETTINGS}, f)

    logger.info("--- Phase 1: Launching LiteLLM Gateway (Background) ---")
    proxy_thread = threading.Thread(
        target=start_litellm_proxy,
        args=(config_filename, args.port),
        daemon=True
    )
    proxy_thread.start()

    time.sleep(3)

    logger.info("--- Phase 2: Starting Orchestration Loop ---")

    while True:
        try:
            config = load_config(args.config)
            active_models = get_static_models()

            # Single squeue query per loop cycle
            all_slurm_jobs = get_user_slurm_jobs()
            
            # Guard: If squeue failed, skip this cycle to avoid false job creation
            if all_slurm_jobs is None:
                logger.warning("⚠️ Slurm query failed. Skipping orchestration reconciliation for this cycle.")
                time.sleep(5)
                continue

            active_squeue_ids = {j["job_id"] for j in all_slurm_jobs}

            # Clean up tracking table
            now = time.time()
            with SUBMITTED_JOBS_LOCK:
                dead_ids = [
                    j_id for j_id, info in SUBMITTED_JOBS.items()
                    if j_id not in active_squeue_ids and (now - info["submitted_at"]) > 60
                ]
                for d_id in dead_ids:
                    SUBMITTED_JOBS.pop(d_id, None)

            # Process clusters concurrently
            with ThreadPoolExecutor(max_workers=max(1, len(config.get("jobs", [])))) as executor:
                futures = {
                    executor.submit(process_single_cluster, job_spec, all_slurm_jobs, args.no_pull): job_spec
                    for job_spec in config.get("jobs", [])
                }
                for future in as_completed(futures):
                    try:
                        results = future.result()
                        if results:
                            active_models.extend(results)
                    except Exception as e:
                        job_spec = futures[future]
                        logger.error(f"Error checking cluster '{job_spec.get('job_name')}': {e}")

            proxy_config = {"model_list": active_models, "litellm_settings": LITELLM_SETTINGS}

            current_on_disk = None
            if os.path.exists(config_filename):
                with open(config_filename, "r") as f:
                    try:
                        current_on_disk = yaml.safe_load(f)
                    except Exception:
                        pass

            if current_on_disk != proxy_config:
                logger.info("Updating physical disk copy")
                with open(config_filename, "w") as f:
                    yaml.dump(proxy_config, f, default_flow_style=False)

                try:
                    from litellm.proxy.proxy_server import llm_router
                    if llm_router is not None:
                        llm_router.set_model_list(active_models)
                        logger.info("🔄 [In-Memory Router Reloaded] Live routing table refreshed successfully.")
                    else:
                        logger.warning("⚠️ LiteLLM router instance is not fully initialized yet.")
                except Exception as reload_err:
                    logger.error(f"❌ Failed to dynamically update LiteLLM router memory: {reload_err}")

                logger.info("🔄 [Routing Table Updated] Active Routing Registry changed:")
                if active_models:
                    for entry in active_models:
                        m_name = entry["model_name"]
                        ep = entry["litellm_params"]["api_base"]
                        m_info = entry.get("model_info", {})
                        logger.info(f"    🔹 Model: {m_name:<20} ➡️ Endpoint: {ep} (Info: {m_info})")
                else:
                    logger.warning("    ⚠️ No active backends are currently mapped.")

        except Exception as loop_err:
            logger.error(f"Error in main orchestrator loop: {loop_err}")

        time.sleep(5)


if __name__ == "__main__":
    main()
