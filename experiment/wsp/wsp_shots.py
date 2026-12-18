"""Does a cognate-heavy few-shot prompt raise the weak animal words?"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

SHOTS = (
    "Spanish: casa. English: house\n"
    "Spanish: agua. English: water\n"
    "Spanish: grande. English: big\n"
    "Spanish: fotografía. English: photograph\n"
    "Spanish: teléfono. English: telephone\n"
    "Spanish: música. English: music\n"
)
WORDS = ["tigre", "lobo", "oso", "cebra", "abeja", "zorro", "medusa", "conejo",
         "tortuga", "dorado", "elefante", "gato", "león", "tiburon", "tiburón",
         "pardo", "cisne", "escorpión", "leopardo", "flamenco", "cocodrilo",
         "camaleón", "pinguino", "pingüino", "aguila", "águila", "ballena", "orca"]


def main():
    device = "mps"
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B", local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen2.5-0.5B", torch_dtype=torch.float32, attn_implementation="sdpa",
        local_files_only=True).to(device).eval()
    ids = torch.tensor([tok.encode(SHOTS, add_special_tokens=False)], device=device)
    past = model(input_ids=ids, use_cache=True).past_key_values
    saved = [(k.detach().clone(), v.detach().clone()) for k, v in zip(past.key_cache, past.value_cache)]
    seen = past.get_seq_length()
    suffixes = [tok.encode(f"Spanish: {w}. English:", add_special_tokens=False) for w in WORDS]
    n, width = len(suffixes), max(len(s) for s in suffixes)
    cache = DynamicCache()
    for li, (k, v) in enumerate(saved):
        cache.update(k.expand(n, -1, -1, -1).contiguous(), v.expand(n, -1, -1, -1).contiguous(), li)
    cache._seen_tokens = seen
    batch = torch.full((n, width), tok.eos_token_id, dtype=torch.long, device=device)
    attn = torch.zeros(n, seen + width, dtype=torch.long, device=device)
    attn[:, :seen] = 1
    for j, s in enumerate(suffixes):
        batch[j, :len(s)] = torch.tensor(s, device=device)
        attn[j, seen:seen + len(s)] = 1
    logits = model(input_ids=batch, attention_mask=attn, past_key_values=cache, use_cache=False).logits.float()
    for j, w in enumerate(WORDS):
        s = suffixes[j]
        logp = torch.log_softmax(logits[j, len(s) - 1], dim=-1)
        topv, topi = torch.topk(logp, 2)
        a = tok.convert_ids_to_tokens(int(topi[0]))
        b = tok.convert_ids_to_tokens(int(topi[1]))
        print(f"{w:16} {a:16} m {float(topv[0]-topv[1]):5.2f}  2nd {b}")


if __name__ == "__main__":
    main()
