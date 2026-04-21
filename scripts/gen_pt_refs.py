"""gen_pt_refs.py — generate PyTorch fp32 references for L and AE outputs.

Uses the same pi0_batch.npz as `prep_e2e_inputs.py`, so the inputs match
prefix_embs.bin / state.bin / noise.bin exactly.

Saves:
  reference/l_ref_pt.npy   — PyTorch fp32 output of 18 `PI0LLayerKV` blocks
                              (same math the CoreML l_kv_blk*.mlpackage exports)
  reference/ae_ref_pt.npy  — PyTorch fp32 final action output via
                              PI0FlowMatching.sample_actions with an fp32 Euler
                              accumulator. This is the apples-to-apples
                              reference: same simplified attention assumptions
                              as the CoreML export, but in fp32 for numerical
                              ground truth.

Differences between this L reference and a "plain" PaliGemma forward:
- No attention mask (bidirectional over all 304 tokens; the export script
  build_ae_pipeline.py does this too).
- positions = arange(S) instead of cumsum(prefix_pad_masks) - 1 (again, matches
  the export).
- No final RMSNorm — the 18 l_kv_blk* packages do not include the final norm.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

# Reuse the exporter's config and weight-loader helpers.
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent.parent / "realtime-vla-mac-swift-test-impl" / "scripts"))
from build_pi0_pytorch import Cfg, load_real_weights  # noqa: E402

from vla_impl_pytorch_pi0._pi0.modeling_pi0 import PI0FlowMatching, make_att_2d_masks  # noqa: E402

# Import the export-script's exact L decoder block definition so the reference
# is apples-to-apples with the CoreML l_kv_blk*.mlpackage artefacts.
sys.path.insert(0, str(ROOT.parent.parent / "realtime-vla-mac-swift-test-impl" / "scripts"))
from build_ae_pipeline import PI0LLayerKV, load_pi0_state_dict  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
REF = REPO / "reference"


def main():
    print("[ref] building Pi0 model")
    cfg = Cfg()
    model = PI0FlowMatching(cfg).eval()
    load_real_weights(model)

    print("[ref] loading pi0_batch.npz")
    batch = np.load(REF / "pi0_batch.npz")
    images = torch.from_numpy(batch["images"])
    img_masks = torch.from_numpy(batch["img_masks"])
    lang_tokens = torch.from_numpy(batch["lang_tokens"])
    lang_masks = torch.from_numpy(batch["lang_masks"])
    state = torch.from_numpy(batch["state"])
    noise = torch.from_numpy(batch["noise"])

    with torch.no_grad():
        print("[ref] embed_prefix → prefix_embs")
        prefix_embs, prefix_pad_masks, prefix_att_masks = model.embed_prefix(
            images, img_masks, lang_tokens, lang_masks)

        # --- L reference (18 PI0LLayerKV blocks, same math as the CoreML export) ---
        print("[ref] L via PI0LLayerKV × 18 (same code path as the CoreML exporter)")
        sd = load_pi0_state_dict()
        x = prefix_embs.float()
        for i in range(18):
            layer = PI0LLayerKV(sd, i).eval()
            x, _, _ = layer(x)
        print(f"[ref] L hidden (pre-final-norm) shape={tuple(x.shape)}  dtype={x.dtype}")
        np.save(REF / "l_ref_pt.npy", x.float().cpu().numpy())

        # --- AE reference (full sample_actions with fp32 Euler accumulator) ---
        att_2d = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        pos_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
        _, past_kv = model.paligemma_with_expert.forward(
            attention_mask=att_2d,
            position_ids=pos_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=True,
            fill_kv_cache=True)

        dt = torch.tensor(-1.0 / cfg.num_steps, dtype=state.dtype)
        x_t = noise.clone()
        time = torch.tensor(1.0, dtype=state.dtype)
        while time >= -dt / 2:
            expanded_time = time.expand(state.shape[0])
            v_t = model.predict_velocity(state, prefix_pad_masks, past_kv, x_t, expanded_time)
            x_t = x_t + dt * v_t  # fp32 accumulator
            time = time + dt

        print(f"[ref] AE final shape={tuple(x_t.shape)}")
        np.save(REF / "ae_ref_pt.npy", x_t.float().cpu().numpy())

    print(f"[ref] wrote {REF/'l_ref_pt.npy'} and {REF/'ae_ref_pt.npy'}")


if __name__ == "__main__":
    main()
