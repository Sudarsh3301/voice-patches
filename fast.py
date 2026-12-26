"""Make Qwen3-TTS fast enough for live calls on a small GPU.

The library builds each 80 ms of sound with about 45 layer calls from Python: 15 steps of a small 5-layer model, then
one step of the 28-layer model. The GPU mostly waits for Python. Here one whole step is recorded as a CUDA graph for
each batch size, and the GPU replays it alone. Same weights, same calculation, same sampling rules.
"""
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from qwen_tts.core.models.modeling_qwen3_tts import apply_rotary_pos_emb, repeat_kv

ROOM = 256  # the memory for past sounds grows in blocks of this many steps


def sample(scores, top_k, temperature):
    scores = scores / temperature
    if top_k:
        scores = scores.masked_fill(scores < scores.topk(top_k)[0][:, -1:], -float("inf"))
    p = scores.softmax(-1)
    return (p / torch.empty_like(p).exponential_()).argmax(-1, keepdim=True)  # torch.multinomial without its CPU check


def pick(scores, do_sample, top_k, temperature):
    return sample(scores, top_k, temperature) if do_sample else scores.argmax(-1, keepdim=True)


def run_layers(layers, x, cos, sin, keys, values, write, read, mask=None, causal=False):
    """All layers of one transformer. write(cache, new) stores new keys or values, read(cache) gives what to look at."""
    b, n, _ = x.shape
    for i, layer in enumerate(layers):
        a, h = layer.self_attn, layer.input_layernorm(x)
        shape = (b, n, -1, a.head_dim)
        q = a.q_norm(a.q_proj(h).view(shape)).transpose(1, 2)
        k = a.k_norm(a.k_proj(h).view(shape)).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        write(keys[i], k)
        write(values[i], a.v_proj(h).view(shape).transpose(1, 2))
        h = F.scaled_dot_product_attention(q, repeat_kv(read(keys[i]), a.num_key_value_groups),
                                           repeat_kv(read(values[i]), a.num_key_value_groups), mask, is_causal=causal)
        x = x + a.o_proj(h.transpose(1, 2).reshape(b, n, -1))
        x = x + layer.mlp(layer.post_attention_layernorm(x))
    return x


def cache(layers, batch, length, like):
    a = layers[0].self_attn
    return [torch.zeros(len(layers), batch, a.config.num_key_value_heads, length, a.head_dim, dtype=like.dtype,
                        device=like.device) for _ in range(2)]


def small_codes(small, x, how):
    """Sound codes 1-15 for one step"""
    steps, start, codes = len(small.lm_head), 0, []
    cos, sin = small.model.rotary_emb(x, torch.arange(steps + 1, device=x.device)[None])
    keys, values = cache(small.model.layers, len(x), steps + 1, x)
    for step in range(steps):
        x = small.small_to_mtp_projection(x)
        end = start + x.shape[1]
        x = run_layers(small.model.layers, x, cos[:, start:end], sin[:, start:end], keys, values,
                       lambda c, new: c[:, :, start:end].copy_(new), lambda c: c[:, :, :end], causal=end - start > 1)
        codes.append(pick(small.lm_head[step](small.model.norm(x[:, -1:]))[:, -1].float(), *how))
        start = end
        if step + 1 < steps:
            x = small.model.codec_embedding[step](codes[-1])
    return torch.cat(codes, 1)


class Step:
    """Memory and recorded graph for one batch size"""

    def __init__(self, talker, batch, room, how, small_how, penalty):
        like = talker.codec_head.weight
        H, V, dev = talker.config.hidden_size, talker.config.vocab_size, like.device
        self.t, self.how, self.small_how, self.penalty = talker, how, small_how, penalty
        self.keys, self.values = cache(talker.model.layers, batch, room, like)
        self.code = torch.zeros(batch, 1, dtype=torch.long, device=dev)
        self.hidden = torch.zeros(batch, 1, H, dtype=like.dtype, device=dev)
        self.text = torch.zeros_like(self.hidden)
        self.at = torch.zeros(1, dtype=torch.long, device=dev)
        self.turn = torch.zeros(batch, 1, dtype=torch.long, device=dev)
        self.mask = torch.zeros(batch, 1, 1, room, dtype=torch.bool, device=dev)
        self.seen = torch.zeros(batch, V, dtype=torch.bool, device=dev)
        self.banned = torch.zeros(1, V, dtype=torch.bool, device=dev)
        self.graph = None

    def choose(self, h):
        s = self.t.codec_head(h)[:, -1].float()
        s = torch.where(self.seen, torch.where(s < 0, s * self.penalty, s / self.penalty), s)
        return pick(s.masked_fill(self.banned, -float("inf")), *self.how)

    def first(self, x, valid):
        """Read the prompt. valid marks the real positions of the left-padded batch."""
        n, m = x.shape[1], self.t.model
        look = torch.ones(n, n, dtype=torch.bool, device=x.device).tril()[None, None] & valid[:, None, None]
        look = look | torch.eye(n, dtype=torch.bool, device=x.device)
        cos, sin = m.rotary_emb(x, (valid.long().cumsum(-1) - 1).clamp(min=0)[None].expand(3, -1, -1))
        self.mask.zero_()
        self.mask[:, 0, 0, :n] = valid
        self.seen.zero_()
        x = run_layers(m.layers, x, cos[0], sin[0], self.keys, self.values,
                       lambda c, new: c[:, :, :n].copy_(new), lambda c: c[:, :, :n], look)
        return m.norm(x[:, -1:])

    def step(self):
        t, sound = self.t, self.t.get_input_embeddings()(self.code)
        rest = small_codes(t.code_predictor, torch.cat([self.hidden, sound], 1), self.small_how)
        tables = t.code_predictor.model.codec_embedding
        x = sound + sum(table(rest[:, i:i + 1]) for i, table in enumerate(tables)) + self.text
        self.mask.index_fill_(3, self.at, True)
        self.seen.scatter_(1, self.code, True)
        cos, sin = t.model.rotary_emb(x, self.turn[None].expand(3, -1, -1))
        x = run_layers(t.model.layers, x, cos[0], sin[0], self.keys, self.values,
                       lambda c, new: c.index_copy_(2, self.at, new), lambda c: c, self.mask)
        h = t.model.norm(x)
        return torch.cat([self.code, rest], 1), h, self.choose(h)

    def __call__(self):
        if self.graph is None:
            keep = self.seen.clone(), self.mask.clone()
            self.step()  # warm-up outside the recording
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.out = self.step()
            self.seen.copy_(keep[0])
            self.mask.copy_(keep[1])
        self.graph.replay()
        return self.out


def speed_up(model):
    """Replace the generation loop of the model. Call it once after loading."""
    talker = model.model.talker
    slow, ready = talker.generate, {}

    @torch.no_grad()
    def generate(inputs_embeds, attention_mask, trailing_text_hidden, tts_pad_embed, max_new_tokens, min_new_tokens=2,
                 do_sample=True, top_k=50, top_p=1.0, temperature=0.9, subtalker_dosample=True, subtalker_top_k=50,
                 subtalker_top_p=1.0, subtalker_temperature=0.9, eos_token_id=None, repetition_penalty=1.05,
                 suppress_tokens=(), **_):
        if top_p < 1.0 or subtalker_top_p < 1.0:
            raise NotImplementedError("the fast loop supports top_k and temperature, not top_p")
        batch, n = inputs_embeds.shape[:2]
        room = -(-(n + max_new_tokens) // ROOM) * ROOM
        key = (batch, room, do_sample, top_k, temperature, subtalker_dosample, subtalker_top_k, subtalker_temperature,
               repetition_penalty)
        if key not in ready:
            ready[key] = Step(talker, batch, room, key[2:5], key[5:8], repetition_penalty)
        s, valid = ready[key], attention_mask.bool()
        s.banned.zero_()
        s.banned[0, list(suppress_tokens)] = True
        s.banned[0, eos_token_id] = min_new_tokens > 0
        h = s.first(inputs_embeds, valid)
        code = s.choose(h)
        done = torch.zeros_like(code, dtype=torch.bool)
        steps = [((h.clone(),), None)]
        s.at.fill_(n)
        s.turn.copy_(valid.sum(-1, keepdim=True))
        for i in range(max_new_tokens - 1):
            s.banned[0, eos_token_id] = i + 1 < min_new_tokens
            s.code.copy_(code)
            s.hidden.copy_(h)
            s.text.copy_(trailing_text_hidden[:, i:i + 1] if i < trailing_text_hidden.shape[1] else tts_pad_embed)
            codes, h, code = s()
            steps.append(((h.clone(),), codes.clone()))
            code = code.masked_fill(done, eos_token_id)
            done = done | (code == eos_token_id)
            if done.all():
                break
            s.at += 1
            s.turn += 1
        return SimpleNamespace(hidden_states=steps)

    talker.generate, talker.slow_generate = generate, slow
    return model
