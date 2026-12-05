import pytest
import torch

pytest.importorskip("transformers")

from src.configuration import OrthrusConfig
from src.eval.metrics import ForwardPassCounter
from src.model import OrthrusLM


def tiny_config(**overrides):
    values = dict(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        block_size=4,
        mask_token_id=63,
        eos_token_id=62,
        pad_token_id=0,
        tie_word_embeddings=True,
        late_noise_reveal_top_m=8,
        late_noise_reveal_rank=4,
        late_noise_entropy_threshold=0.0,
    )
    values.update(overrides)
    config = OrthrusConfig(**values)
    config._attn_implementation = "eager"
    return config


def test_late_noise_adapter_zero_init_and_checkpoint_roundtrip(tmp_path):
    torch.manual_seed(0)
    model = OrthrusLM(tiny_config())
    assert torch.count_nonzero(model.late_noise_out_diff.weight) == 0
    with torch.no_grad():
        model.late_noise_out_diff.weight.normal_(0, 0.01)
    model.save_pretrained(tmp_path)

    loaded = OrthrusLM.from_pretrained(tmp_path)
    assert loaded.config.late_noise_reveal_top_m == 8
    assert loaded.config.late_noise_reveal_rank == 4
    assert loaded.config.late_noise_entropy_threshold == 0.0
    torch.testing.assert_close(
        loaded.late_noise_in_diff.weight, model.late_noise_in_diff.weight)
    torch.testing.assert_close(
        loaded.late_noise_out_diff.weight, model.late_noise_out_diff.weight)


def test_late_noise_generate_uses_two_passes_per_cycle():
    torch.manual_seed(7)
    model = OrthrusLM(tiny_config()).eval()
    with torch.no_grad():
        model.late_noise_in_diff.weight.normal_(0, 0.01)
        model.late_noise_out_diff.weight.normal_(0, 0.01)
    prompt = torch.tensor([[1, 2, 3]])
    counter = ForwardPassCounter(model)
    with torch.inference_mode(), counter:
        output = model.generate(
            input_ids=prompt, max_new_tokens=9,
            temperature=1.0, top_k=0, top_p=1.0,
        )
    assert output.shape == (1, prompt.shape[1] + 9)
    # One initial AR prefill, then exactly one diffusion + one AR pass per cycle.
    assert counter.count >= 3
    assert (counter.count - 1) % 2 == 0
