import json
import os
import subprocess
import sys
from pathlib import Path

import safetensors.torch
import torch
import torch.distributed.checkpoint as dcp


def test_qwen35_critic_export_restores_hf_linear_attention_rows(tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    (base / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3_5",
                "text_config": {
                    "hidden_size": 4,
                    "num_hidden_layers": 1,
                    "num_attention_heads": 2,
                    "num_key_value_heads": 2,
                    "linear_num_key_heads": 2,
                    "linear_num_value_heads": 4,
                    "linear_key_head_dim": 1,
                    "linear_value_head_dim": 1,
                    "layer_types": ["linear_attention"],
                },
            }
        )
    )
    head = torch.arange(4.0).view(1, 4)
    state, expected = {"output_layer.weight": head}, {}
    for name, shape in (("in_proj_qkv", (8, 4)), ("conv1d", (8, 1, 3))):
        weight = torch.arange(8 * shape[-1], dtype=torch.float32).reshape(shape)
        suffix = f"linear_attn.{name}.weight"
        state["decoder.layers.0.self_attention." + suffix] = weight
        expected["model.language_model.layers.0." + suffix] = weight[[0, 4, 1, 5, 2, 3, 6, 7]]
    safetensors.torch.save_file(expected, base / "model.safetensors")
    dcp.save(state, checkpoint_id=tmp_path / "ckpt", no_dist=True)
    out = tmp_path / "export"
    root = Path(__file__).resolve().parents[3]
    subprocess.run(
        [sys.executable, "-m", "scripts.miles.critic_to_hf", "--input-dir", str(tmp_path / "ckpt"), "--base-hf-dir", str(base), "--out", str(out)],
        cwd=root,
        check=True,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
    )
    assert torch.equal(torch.load(out / "value_head.pt")["weight"], head)
    actual = safetensors.torch.load_file(out / "critic.safetensors")
    assert actual.keys() == expected.keys()
    for name in expected:
        assert torch.equal(actual[name], expected[name])
