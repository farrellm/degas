from typing import Any

import pytest

from degas_worker.families.lora import (
    adapter_name,
    diffs_as_loras,
    expert_loras,
    fibo2_lora_state,
    fold_alphas,
    kohya_modules,
    peft_lora_names,
    plan_loras,
    qwen21_lora_state,
    single_loras,
    strip_text_model,
)


def test_first_application_loads_everything() -> None:
    plan = plan_loras({}, [("a", 0.8), ("b", 1.0)])
    assert plan.remove == []
    assert plan.add == [("a", adapter_name("a")), ("b", adapter_name("b"))]
    assert plan.names == [adapter_name("a"), adapter_name("b")]
    assert plan.weights == [0.8, 1.0]


def test_only_the_difference_is_loaded_and_removed() -> None:
    applied = {"a": adapter_name("a"), "b": adapter_name("b")}
    plan = plan_loras(applied, [("b", 0.5), ("c", 1.0)])
    assert plan.remove == [adapter_name("a")]
    assert plan.add == [("c", adapter_name("c"))]
    assert plan.names == [adapter_name("b"), adapter_name("c")]
    assert plan.weights == [0.5, 1.0]


def test_no_loras_removes_all() -> None:
    plan = plan_loras({"a": "lora_x"}, [])
    assert (plan.remove, plan.add, plan.names) == (["lora_x"], [], [])


def test_adapter_names_are_stable_and_flat() -> None:
    name = adapter_name("loras/sdxl/film.v3.safetensors")
    assert name == adapter_name("loras/sdxl/film.v3.safetensors")
    assert "." not in name
    assert "/" not in name


def test_strip_text_model_only_touches_its_prefix() -> None:
    keys = {
        "text_encoder.text_model.encoder.layers.0.mlp.fc1.lora_linear_layer.down.weight": 1,
        "text_encoder_2.text_model.encoder.layers.0.mlp.fc1.lora_linear_layer.down.weight": 2,
        "unet.mid_block.attentions.0.proj_in.lora.down.weight": 3,
    }
    assert strip_text_model(keys, "text_encoder") == {
        "text_encoder.encoder.layers.0.mlp.fc1.lora_linear_layer.down.weight": 1,
        "text_encoder_2.text_model.encoder.layers.0.mlp.fc1.lora_linear_layer.down.weight": 2,
        "unet.mid_block.attentions.0.proj_in.lora.down.weight": 3,
    }


def test_single_loras_are_the_specs_list() -> None:
    lora = {"path": "loras/sdxl/a.safetensors", "weight": 0.8, "size": 10}
    spec: Any = {"loras": [lora]}
    none: Any = {}
    assert single_loras(spec) == [lora]
    assert single_loras(none) == []


def test_expert_loras_send_each_half_to_its_expert() -> None:
    high = {"path": "loras/wan22/a_high_noise.safetensors", "weight": 1.0, "size": 1}
    low = {"path": "loras/wan22/a_low_noise.safetensors", "weight": 0.9, "size": 2}
    only_low = {"path": "loras/wan22/b_low_noise.safetensors", "weight": 0.5, "size": 3}
    single = {"path": "loras/wan22/c.safetensors", "weight": 0.7, "size": 4}
    spec: Any = {"loras": [{"high": high, "low": low}, {"low": only_low}, single]}
    assert expert_loras(spec) == [
        (high, "transformer"),
        (low, "transformer_2"),
        (only_low, "transformer_2"),
        (single, "transformer"),
    ]


class _Tensor:
    """Enough of a tensor for the state-dict fixes: rows of numbers, or a scalar."""

    def __init__(self, rows: Any) -> None:
        self.rows = rows

    @property
    def shape(self) -> tuple[int, ...]:
        if not isinstance(self.rows, list):
            return ()
        return (len(self.rows), len(self.rows[0]))

    def __getitem__(self, index: slice | tuple[slice, slice]) -> "_Tensor":
        if isinstance(index, tuple):
            rows, cols = index
            return _Tensor([row[cols] for row in self.rows[rows]])
        return _Tensor(self.rows[index])

    def __mul__(self, scale: float) -> "_Tensor":
        return _Tensor([[x * scale for x in row] for row in self.rows])

    def __float__(self) -> float:
        return float(self.rows)


def _rows(state: dict[str, Any]) -> dict[str, Any]:
    return {key: value.rows for key, value in state.items()}


def test_fold_alphas_scales_lora_a_and_drops_the_alpha() -> None:
    block = "diffusion_model.transformer_blocks.0.attn1.to_k"
    state = {
        f"{block}.lora_A.weight": _Tensor([[1.0, 2.0], [3.0, 4.0]]),  # rank 2
        f"{block}.lora_B.weight": _Tensor([[5.0, 6.0]]),
        f"{block}.alpha": _Tensor(4.0),
    }
    assert _rows(fold_alphas(state)) == {
        f"{block}.lora_A.weight": [[2.0, 4.0], [6.0, 8.0]],
        f"{block}.lora_B.weight": [[5.0, 6.0]],
    }


def _eye(n: int, like: Any) -> _Tensor:
    return _Tensor([[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)])


def test_a_weight_difference_becomes_an_exact_lora() -> None:
    # Krea2FilterBypass: the text fusion's 12-layer mix, a 1 x 12 Linear.
    mix = "diffusion_model.txtfusion.projector"
    wide = "diffusion_model.blocks.0.attn.wq"
    state = {
        f"{mix}.diff": _Tensor([[0.0, -0.5, -0.9]]),
        f"{wide}.diff": _Tensor([[1.0], [2.0]]),  # out > in: the identity goes first
        f"{wide}.bias.diff": _Tensor(0.0),
    }
    out = diffs_as_loras(state, _eye)
    assert _rows(out) == {
        f"{mix}.lora_A.weight": [[0.0, -0.5, -0.9]],
        f"{mix}.lora_B.weight": [[1.0]],
        f"{wide}.lora_A.weight": [[1.0]],
        f"{wide}.lora_B.weight": [[1.0], [2.0]],
        f"{wide}.bias.diff": 0.0,
    }


def test_kohya_up_down_names_become_peft_names_and_alphas_fold_in() -> None:
    block = "diffusion_model.transformer_blocks.0.attn1.to_k"
    state = {
        f"{block}.lora_down.weight": _Tensor([[1.0, 2.0], [3.0, 4.0]]),  # rank 2
        f"{block}.lora_up.weight": _Tensor([[5.0, 6.0]]),
        f"{block}.alpha": _Tensor(1.0),
    }
    assert _rows(fold_alphas(peft_lora_names(state))) == {
        f"{block}.lora_A.weight": [[0.5, 1.0], [1.5, 2.0]],
        f"{block}.lora_B.weight": [[5.0, 6.0]],
    }


def test_qwen21_lora_keys_get_one_prefix_and_alphas_are_folded_in() -> None:
    block = "transformer.transformer_blocks.0.attn.to_k"
    state = {
        f"{block}.lora_A.weight": _Tensor([[1.0, 2.0], [3.0, 4.0]]),  # rank 2
        f"{block}.lora_B.weight": _Tensor([[5.0, 6.0]]),
        f"{block}.alpha": _Tensor(1.0),
    }
    out = "diffusion_model.transformer_blocks.0.attn.to_k"
    assert _rows(qwen21_lora_state(state)) == {
        f"{out}.lora_A.weight": [[0.5, 1.0], [1.5, 2.0]],
        f"{out}.lora_B.weight": [[5.0, 6.0]],
    }


def test_qwen21_lora_fused_gate_is_split_between_its_two_layers() -> None:
    mlp = "diffusion_model.transformer_blocks.3.img_mlp"
    state = {
        f"{mlp}.gate_up.lora_A.weight": _Tensor([[1.0, 2.0]]),
        f"{mlp}.gate_up.lora_B.weight": _Tensor([[1.0], [2.0], [3.0], [4.0]]),
        f"{mlp}.out.lora_A.weight": _Tensor([[7.0]]),
    }
    assert _rows(qwen21_lora_state(state)) == {
        f"{mlp}.gate_layer.lora_A.weight": [[1.0, 2.0]],
        f"{mlp}.proj.lora_A.weight": [[1.0, 2.0]],
        f"{mlp}.gate_layer.lora_B.weight": [[1.0], [2.0]],
        f"{mlp}.proj.lora_B.weight": [[3.0], [4.0]],
        f"{mlp}.out.lora_A.weight": [[7.0]],
    }


def test_fibo2_comfy_fused_attention_is_split_by_rows() -> None:
    attn = "diffusion_model.layers.0.attention"
    cross = "diffusion_model.layers.6.cross_attention"
    down = [[1.0, 2.0]]
    state = {
        f"{attn}.qkv.lora_A.weight": _Tensor(down),
        f"{attn}.qkv.lora_B.weight": _Tensor([[1.0], [2.0], [3.0]]),
        f"{attn}.qkv.alpha": _Tensor(1.0),
        f"{attn}.out.lora_A.weight": _Tensor(down),
        f"{cross}.to_kv.lora_A.weight": _Tensor(down),
        f"{cross}.to_kv.lora_B.weight": _Tensor([[4.0], [5.0], [6.0], [7.0]]),
        f"{cross}.to_out.lora_B.weight": _Tensor([[8.0]]),
        f"{cross}.to_q.lora_B.weight": _Tensor([[9.0]]),
    }
    assert _rows(fibo2_lora_state(state)) == {
        "layers.0.attention.to_q.lora_A.weight": down,
        "layers.0.attention.to_k.lora_A.weight": down,
        "layers.0.attention.to_v.lora_A.weight": down,
        "layers.0.attention.to_q.lora_B.weight": [[1.0]],
        "layers.0.attention.to_k.lora_B.weight": [[2.0]],
        "layers.0.attention.to_v.lora_B.weight": [[3.0]],
        "layers.0.attention.to_out.0.lora_A.weight": down,
        "layers.6.cross_attention.to_k.lora_A.weight": down,
        "layers.6.cross_attention.to_v.lora_A.weight": down,
        "layers.6.cross_attention.to_k.lora_B.weight": [[4.0], [5.0]],
        "layers.6.cross_attention.to_v.lora_B.weight": [[6.0], [7.0]],
        "layers.6.cross_attention.to_out.0.lora_B.weight": [[8.0]],
        "layers.6.cross_attention.to_q.lora_B.weight": [[9.0]],
    }


def test_fibo2_comfy_padded_ffn_loses_its_padding() -> None:
    # Hidden width 2, padded to 3: w13's up rows are w1 (0, 1), padding, w3 (3, 4), padding.
    ffn = "diffusion_model.perceiver.layers.0.ffn"
    state = {
        f"{ffn}.w13.lora_A.weight": _Tensor([[1.0, 2.0]]),
        f"{ffn}.w13.lora_B.weight": _Tensor([[0.0], [1.0], [9.0], [3.0], [4.0], [9.0]]),
        f"{ffn}.w2.lora_A.weight": _Tensor([[1.0, 2.0, 9.0]]),
        f"{ffn}.w2.lora_B.weight": _Tensor([[5.0], [6.0]]),
    }
    out = "perceiver.layers.0.ffn"
    assert _rows(fibo2_lora_state(state, hidden=2)) == {
        f"{out}.w1.lora_A.weight": [[1.0, 2.0]],
        f"{out}.w3.lora_A.weight": [[1.0, 2.0]],
        f"{out}.w1.lora_B.weight": [[0.0], [1.0]],
        f"{out}.w3.lora_B.weight": [[3.0], [4.0]],
        f"{out}.w2.lora_A.weight": [[1.0, 2.0]],
        f"{out}.w2.lora_B.weight": [[5.0], [6.0]],
    }


def test_fibo2_diffusers_keys_pass_through() -> None:
    names = [
        "layers.0.attention.to_q",
        "layers.0.attention.to_out.0",
        "layers.0.feed_forward.w1",
        "layers.0.feed_forward.w2",
        "x_embedder",
    ]
    state = {f"transformer.{n}.lora_A.weight": _Tensor([[1.0, 2.0]]) for n in names}
    assert _rows(fibo2_lora_state(state, hidden=2)) == {
        f"{n}.lora_A.weight": [[1.0, 2.0]] for n in names
    }


def test_kohya_modules_name_each_module_with_its_keys() -> None:
    q = "diffusion_model.layers.0.proj.q"
    o = "diffusion_model.layers.0.proj.o"
    keys = [
        f"{q}.lora_down.weight",
        f"{q}.lora_up.weight",
        f"{q}.alpha",
        f"{o}.lora_down.weight",
        f"{o}.lora_up.weight",
    ]
    assert kohya_modules(keys) == {
        "layers.0.proj.o": (f"{o}.lora_down.weight", f"{o}.lora_up.weight", None),
        "layers.0.proj.q": (f"{q}.lora_down.weight", f"{q}.lora_up.weight", f"{q}.alpha"),
    }


@pytest.mark.parametrize(
    ("keys", "message"),
    [
        (["diffusion_model.layers.0.proj.q.lora_down.weight"], "has no"),
        (["diffusion_model.layers.0.proj.q.lora_A.weight"], "No kohya"),
    ],
)
def test_kohya_modules_reject_other_files(keys: list[str], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        kohya_modules(keys)
