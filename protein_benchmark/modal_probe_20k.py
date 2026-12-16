"""Manual zero-retraining evaluation on the existing Modal volume."""

import json
from pathlib import Path

import modal

app = modal.App("hnet-protein-probe-20k")
volume = modal.Volume.from_name("hnet-protein-data", create_if_missing=False)
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("torch==2.5.1", index_url="https://download.pytorch.org/whl/cu121")
         .pip_install("tokenizers==0.21.4")
         .add_local_python_source("protein_benchmark"))


@app.function(image=image, gpu="L40S", cpu=4, memory=16384,
              volumes={"/data": volume}, timeout=900, retries=0, max_containers=1)
def run_gpu():
    import torch
    from protein_benchmark.probe_20k import (
        annotations, annotated_records, run_probes, statistical_baselines, validation_records,
    )
    from protein_benchmark.scale_run import load_swissprot

    torch.set_num_threads(4)
    groups, _ = load_swissprot("/data/swissprot-25k.tsv")
    baselines = statistical_baselines(groups["train"], groups["validation"])
    print("Statistical baselines: " + json.dumps(baselines, sort_keys=True), flush=True)
    records = validation_records("/data/swissprot-25k.tsv")
    cache = annotations(records, "/data/swissprot-25k-val-features-v2.json", commit=volume.commit)
    labeled = annotated_records(records, cache["entries"])
    result = run_probes(labeled, "/data/checkpoints/20k-v1", "cuda")
    result.update(validation_proteins=len(records), annotation_release=cache["release"],
                  corpus_sha256=cache["corpus_sha256"], device=torch.cuda.get_device_name(),
                  statistical_baselines=baselines, test_reserved=True)
    return result


@app.local_entrypoint()
def main(output: str = "results/protein-probe-20k-v1.json"):
    result = run_gpu.remote()
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)
    def fmt(v):
        return "—" if v is None else f"{v:.4f}"
    print("| Routing | Coil mean/median | Helix mean/median | Strand mean/median | Site mean/median | SS F1/recall | Domain F1/recall |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    for arm, row in result["probe_a"].items():
        lengths = ["/".join(fmt(row["chunk_lengths"][k][m]) for m in ("mean", "median"))
                   for k in ("coil", "helix", "strand", "active_binding")]
        boundaries = ["/".join(fmt(row["boundaries"][k][m]) for m in ("f1", "recall"))
                      for k in ("secondary_structure", "domain")]
        print("| " + " | ".join([arm, *lengths, *boundaries]) + " |")
    if result["probe_b_status"] == "infeasible":
        print("Probe B infeasible: " + result["probe_b_reason"])
        return
    print("\n| Arm | No-skip F1 | With-skip F1 | No-skip Coil/Helix/Strand acc |")
    print("| --- | ---: | ---: | --- |")
    for arm, row in result["probe_b"].items():
        ws = result.get("probe_b_with_skip", {}).get(arm, {})
        accs = "/".join(fmt(row["per_class_accuracy"][k]) for k in ("coil", "helix", "strand"))
        print(f"| {arm} | {fmt(row['macro_f1'])} | {fmt(ws.get('macro_f1'))} | {accs} |")
    if "statistical_baselines" in result:
        print("\nStatistical baselines:", json.dumps(result["statistical_baselines"], sort_keys=True))
