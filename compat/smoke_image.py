"""Compatibility smoke test for the SAM3 image-inference paths used downstream.

Covers only:
  1. README "Basic Usage -> For Image" (build model, set_image, set_text_prompt).
  2. Internal APIs: `Sam3Processor._forward_grounding` and
     `model.backbone.forward_text`, used to cache text embeddings and reuse
     them across many images.

Runs inside the environment under test and writes a JSON report.
Exit code is 0 only if every step passes.
"""

import argparse
import hashlib
import inspect
import json
import platform
import sys
import time
import traceback
from pathlib import Path

EXPECTED_SHA256 = "9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e"
REPO_ROOT = Path(__file__).resolve().parent.parent
IMAGES = {
    "truck.jpg": {"truck": 1, "wheel": 2},
    "groceries.jpg": {"paper bag": 3, "car": 1},
    "test_image.jpg": {"child": 5, "basketball hoop": 1},
}

report = {"python": platform.python_version(), "steps": {}}


def step(name):
    def deco(fn):
        def run(*args, **kwargs):
            t0 = time.time()
            try:
                result = fn(*args, **kwargs)
                report["steps"][name] = {
                    "ok": True,
                    "seconds": round(time.time() - t0, 2),
                    "detail": result if not callable(result) else None,
                }
                print(f"[PASS] {name}", flush=True)
                return result
            except BaseException as e:  # noqa: BLE001
                report["steps"][name] = {
                    "ok": False,
                    "seconds": round(time.time() - t0, 2),
                    "error": f"{type(e).__name__}: {e}",
                    "traceback": traceback.format_exc(),
                }
                print(f"[FAIL] {name}: {type(e).__name__}: {e}", flush=True)
                raise

        return run

    return deco


@step("checkpoint_sha256")
def check_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    digest = h.hexdigest()
    assert digest == EXPECTED_SHA256, f"sha256 mismatch: {digest}"
    return digest


@step("import_versions")
def import_versions():
    import numpy
    import PIL
    import timm
    import torch
    import torchvision

    import sam3  # noqa: F401

    versions = {
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "numpy": numpy.__version__,
        "timm": timm.__version__,
        "pillow": PIL.__version__,
        "cuda_available": torch.cuda.is_available(),
    }
    report["versions"] = versions
    return versions


@step("internal_api_exists")
def check_internal_api():
    from sam3.model.sam3_image import Sam3Image
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model.vl_combiner import SAM3VLBackbone

    assert callable(getattr(Sam3Processor, "_forward_grounding", None))
    assert callable(getattr(SAM3VLBackbone, "forward_text", None))
    assert callable(getattr(Sam3Image, "_get_dummy_prompt", None))

    fg = list(inspect.signature(Sam3Processor._forward_grounding).parameters)
    ft = list(inspect.signature(SAM3VLBackbone.forward_text).parameters)
    assert fg == ["self", "state"], fg
    for p in ("captions", "device"):
        assert p in ft, f"forward_text lost parameter {p!r}: {ft}"
    return {"_forward_grounding": fg, "forward_text": ft}


def to_cpu(state):
    return {
        "boxes": state["boxes"].detach().float().cpu(),
        "scores": state["scores"].detach().float().cpu(),
        "masks": state["masks"].detach().cpu(),
    }


@step("build_model")
def build_model(ckpt, device):
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    model = build_sam3_image_model(
        checkpoint_path=ckpt, load_from_HF=False, device=device
    )
    # Low threshold so even weak detections exercise the box/mask post-processing.
    return Sam3Processor(model, device=device, confidence_threshold=0.3)


@step("readme_image_flow")
def readme_flow(processor):
    from PIL import Image

    out = {}
    for fname, prompts in IMAGES.items():
        image = Image.open(REPO_ROOT / "assets" / "images" / fname).convert("RGB")
        state = processor.set_image(image)
        for prompt, min_count in prompts.items():
            output = processor.set_text_prompt(state=state, prompt=prompt)
            masks, boxes, scores = output["masks"], output["boxes"], output["scores"]
            n = int(scores.numel())
            assert masks.shape[0] == boxes.shape[0] == n
            assert boxes.ndim == 2 and boxes.shape[-1] == 4
            assert bool(boxes.isfinite().all()) and bool(scores.isfinite().all())
            assert n >= min_count, f"{fname}:{prompt}: {n} < {min_count} detections"
            out[f"{fname}:{prompt}"] = {
                "count": n,
                "scores": sorted(scores.float().cpu().tolist(), reverse=True),
            }
    report["outputs"] = out  # used by run_matrix.py for cross-version drift
    return {k: v["count"] for k, v in out.items()}


@step("cached_text_embedding_flow")
def cached_text_flow(processor, device):
    import torch
    from PIL import Image

    all_prompts = sorted({p for ps in IMAGES.values() for p in ps})
    # Cache the text embedding for each prompt once.
    cache = {
        p: processor.model.backbone.forward_text([p], device=device)
        for p in all_prompts
    }
    for p, v in cache.items():
        for k in ("language_features", "language_mask", "language_embeds"):
            assert k in v, f"forward_text output for {p!r} lacks {k!r}: {list(v)}"

    mismatches = []
    detail = {}
    for fname in IMAGES:
        image = Image.open(REPO_ROOT / "assets" / "images" / fname).convert("RGB")
        base_state = processor.set_image(image)
        for prompt in all_prompts:
            # Reference: the public API.
            ref = to_cpu(
                processor.set_text_prompt(state=dict(base_state), prompt=prompt)
            )
            # Cached: reuse the text embedding through the internal API.
            state = dict(base_state)
            state["backbone_out"] = dict(base_state["backbone_out"])
            state["backbone_out"].update(cache[prompt])
            state["geometric_prompt"] = processor.model._get_dummy_prompt()
            got = to_cpu(processor._forward_grounding(state))

            same = (
                ref["scores"].shape == got["scores"].shape
                and torch.allclose(ref["scores"], got["scores"], atol=1e-4)
                and torch.allclose(ref["boxes"], got["boxes"], atol=1e-2)
            )
            detail[f"{fname}:{prompt}"] = int(got["scores"].numel())
            if not same:
                mismatches.append(f"{fname}:{prompt}")
    assert not mismatches, f"cached path differs from set_text_prompt: {mismatches}"
    return detail


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="path to sam3.pt")
    ap.add_argument("--device", default=None)
    ap.add_argument("--report", default=None, help="write JSON report here")
    ap.add_argument("--skip-sha256", action="store_true")
    ap.add_argument("--no-autocast", action="store_true")
    args = ap.parse_args()

    ok = True
    try:
        if not args.skip_sha256:
            check_sha256(args.ckpt)
        import_versions()
        check_internal_api()
        import torch

        device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        report["device"] = device
        # The official example notebooks run under bf16 autocast; fp32 weights
        # without autocast hit a dtype mismatch in vitdet on every Python version.
        use_amp = device == "cuda" and not args.no_autocast
        report["autocast_bf16"] = use_amp
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            processor = build_model(args.ckpt, device)
            readme_flow(processor)
            cached_text_flow(processor, device)
    except BaseException:  # noqa: BLE001
        ok = False
    report["ok"] = ok
    if args.report:
        Path(args.report).write_text(json.dumps(report, indent=2, default=str))
    print("RESULT:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
