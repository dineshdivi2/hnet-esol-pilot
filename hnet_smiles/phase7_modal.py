"""Extract the three frozen Phase 7 representations in one detached GPU invocation."""

import hashlib
import json
from pathlib import Path
import re
import time

import modal

MODEL_NAMES = ("learned", "fixed", "byte")
CHECKPOINT_RUN = "chembl36-million-01"
WALL_SECONDS = 1050
STARTUP_SECONDS = 90
SCALEDOWN_SECONDS = 2
# Budget at list rates, allowing a 30-second grace beyond configured timeouts.
LIST_RATE_USD_PER_SECOND = 0.000542 + 0.0000131 + 8 * 0.00000222
COMPUTE_ESTIMATE_USD = (WALL_SECONDS + STARTUP_SECONDS + SCALEDOWN_SECONDS + 30) * LIST_RATE_USD_PER_SECOND

app = modal.App("hnet-phase7-frozen")
volume = modal.Volume.from_name("original-hnet-smiles-smoke", create_if_missing=False)
if modal.is_local():
    # Image construction belongs to the submitting CLI. The extraction image
    # contains the runtime modules, but not the separate experiment launcher.
    from hnet_smiles.modal_smoke import million_transfer_image

    image = million_transfer_image
else:
    image = None


@app.function(image=image, gpu="L40S", cpu=(1, 1), memory=(8192, 8192), timeout=WALL_SECONDS,
              startup_timeout=STARTUP_SECONDS, scaledown_window=SCALEDOWN_SECONDS, max_containers=1,
              retries=0, volumes={"/runs": volume})
def extract(run_id: str, protocol: bytes, protocol_sha256: str):
    import numpy as np
    import torch

    from hnet_smiles.corpus import batches
    from hnet_smiles.downstream import assert_budget
    from hnet_smiles.hierarchical_probe import readouts
    from hnet_smiles.million_pretraining import FULL_SHA
    from hnet_smiles.million_transfer import byte_readouts, load_pretrained
    from hnet_smiles.train import DEVICE

    spec = json.loads(protocol)
    if spec["schema"] != 1 or spec["corpus_sha256"] != FULL_SHA:
        raise ValueError("Expected a prepared Phase 7 protocol for the original 1M corpus")
    texts = spec["texts"]
    if not texts or texts != sorted(set(texts)) or any(not 0 < len(t.encode()) <= 256 for t in texts):
        raise ValueError("Invalid extraction text manifest")
    root = Path("/runs")
    directory = root / "phase7" / run_id
    directory.mkdir(parents=True, exist_ok=False)
    began = time.monotonic()
    deadline = began + WALL_SECONDS - 50
    status = dict(phase="representation_extraction", status="running", models_completed=0,
                  models_total=len(MODEL_NAMES), protocol_sha256=protocol_sha256,
                  compute_estimate_usd=COMPUTE_ESTIMATE_USD)

    def persist(**update):
        status.update(update, elapsed_seconds=round(time.monotonic() - began, 1))
        temporary = directory / "status.json.tmp"
        temporary.write_text(json.dumps(status), encoding="utf-8")
        temporary.replace(directory / "status.json")
        volume.commit()

    persist()
    try:
        for name in MODEL_NAMES:
            assert_budget(deadline)
            persist(model=name, serializations_completed=0, serializations_total=len(texts))
            model, identity = load_pretrained(name, root / f"{CHECKPOINT_RUN}-{name}", expected=5)
            model.requires_grad_(False).eval()
            positions, parts = {}, {}
            for offset, batch in enumerate(batches(texts, 256)):
                features = (byte_readouts(model, batch, deadline, native=True) if name == "byte"
                            else readouts(model, batch, DEVICE, deadline, positions=positions, completed=True))
                for key, tensor in features.items():
                    parts.setdefault(key, []).append(tensor.cpu().numpy())
                if (offset + 1) % 16 == 0:
                    persist(serializations_completed=min((offset + 1) * 256, len(texts)))
            assert_budget(deadline)
            native = {key: np.concatenate(chunks) for key, chunks in parts.items()}
            projected = {}
            for key, values in native.items():
                if not np.isfinite(values).all():
                    raise ValueError(f"{name}/{key}: nonfinite representations")
                rng = torch.Generator().manual_seed(spec["config"]["projection_seed"])
                weights = torch.randn(values.shape[1], 128, generator=rng)
                projected[key] = (torch.nn.functional.normalize(torch.from_numpy(values), dim=-1) @ weights).numpy()
            metadata = dict(checkpoint=identity, packed_positions=sum(len(text.encode()) + 1 for text in texts),
                            captured_positions=positions, protocol_sha256=status["protocol_sha256"])
            temporary = directory / f"{name}.tmp"
            with temporary.open("wb") as stream:
                np.savez(stream, metadata=json.dumps(metadata), **{
                    f"{space}__{key}": values for space, arrays in (("native", native), ("p128", projected))
                    for key, values in arrays.items()
                })
            temporary.replace(directory / f"{name}.npz")
            persist(models_completed=status["models_completed"] + 1, serializations_completed=len(texts))
            del model, identity, features, parts, native, projected
            torch.cuda.empty_cache()
        persist(status="complete", phase="ready_for_cpu_evaluation", model=None)
    except Exception as error:
        persist(status="failed", error=f"{type(error).__name__}: {error}")
        raise


@app.local_entrypoint()
def main(run_id: str, protocol: str):
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,47}", run_id):
        raise ValueError("Invalid run ID")
    raw = Path(protocol).read_bytes()
    spec = json.loads(raw)
    limit = float(spec["config"]["compute_budget_usd"])
    if spec["config"]["checkpoint_run"] != CHECKPOINT_RUN:
        raise ValueError("Expected the original 1M checkpoint run")
    if not COMPUTE_ESTIMATE_USD <= limit <= 0.75:
        raise ValueError(f"Configured compute estimate is ${COMPUTE_ESTIMATE_USD:.3f}, capped at $0.75")
    print(f"Run {run_id}, estimated compute limit ${COMPUTE_ESTIMATE_USD:.3f}, one L40S invocation", flush=True)
    request = {key: spec[key] for key in ("schema", "corpus_sha256", "texts")}
    request["config"] = {"projection_seed": spec["config"]["projection_seed"]}
    extract.remote(run_id, json.dumps(request, separators=(",", ":")).encode(), hashlib.sha256(raw).hexdigest())
