"""Compatibility helpers for the instructor-provided HF backend."""
from __future__ import annotations


def prepare_chat_template_ids(rendered, device):
    """Return an input-id tensor when a tokenizer returns a mapping/container."""
    if hasattr(rendered, "get"):
        rendered = rendered.get("input_ids", rendered)
    elif hasattr(rendered, "input_ids"):
        rendered = rendered.input_ids

    if hasattr(rendered, "to"):
        return rendered.to(device)
    raise TypeError("Chat template output did not contain a tensor input_ids value")


def install_hf_backend_compat(backend):
    """Normalize chat-template input for HF transformers compatibility."""
    if getattr(backend, "name", None) != "hf":
        return backend

    torch = backend.torch
    cfg = backend.cfg

    def generate(messages, seed):
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        decoding = cfg["decoding"]
        rendered = backend.tok.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_tensors="pt",
        )
        ids = prepare_chat_template_ids(rendered, backend.model.device)
        with torch.no_grad():
            output = backend.model.generate(
                ids,
                max_new_tokens=decoding["max_new_tokens"],
                do_sample=decoding["temperature"] > 0,
                temperature=decoding["temperature"],
                top_p=decoding["top_p"],
                pad_token_id=backend.tok.eos_token_id,
            )
        new = output[0][ids.shape[1]:]
        text = backend.tok.decode(new, skip_special_tokens=True)
        return text, int(ids.shape[1]), int(new.shape[0])

    backend.generate = generate
    return backend
