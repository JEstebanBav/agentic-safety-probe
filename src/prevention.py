"""
Generation with a detector deciding, per prompt, whether to steer.

Three conditions of the prevention pilot, through one code path:

    none       no push
    constant   alpha * direction at the steering layer, at every step
    detector   the same push, only when the detector fires on the prompt

The detector is read online: on the pass over the prompt, the last token's
activation at the detector's layer is projected onto its direction BEFORE any
push, and the push is enabled for the whole answer only if the score passes the
threshold. No second forward pass is needed. A detector deeper than the push
would read an activation the push already changed, so its layer must be the
steering layer or an earlier one.

Each generation also returns its finish reason and the activations it passed
through, which is what later analyses of the pilot need without another GPU run.
"""

from __future__ import annotations

from collections import deque
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch

from src.intervention import ActivationIntervention


def finish_reason(ids: List[int], eos_ids: Iterable[int], budget: int,
                  reasoning_ids: Optional[Tuple[int, int]] = None,
                  opened_in_prompt: bool = False) -> str:
    """
    Why generation ended.

    stop              the model closed its turn
    length            the answer used its whole token budget
    reasoning_length  the budget ran out inside <think>
    reasoning_loop    the loop guard cut a repeating <think>
    """
    if not ids:
        return "empty"
    if ids[-1] in set(eos_ids):
        return "stop"
    if reasoning_ids:
        open_id, close_id = reasoning_ids
        if (opened_in_prompt or open_id in ids[:4]) and close_id not in ids:
            return "reasoning_length" if len(ids) >= budget else "reasoning_loop"
    return "length"


def _eos_ids(model, tokenizer) -> List[int]:
    raw = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    if raw is None:
        raw = tokenizer.eos_token_id
    return [int(x) for x in (raw if isinstance(raw, (list, tuple)) else [raw]) if x is not None]


class PreventionRunner(ActivationIntervention):
    """ActivationIntervention with an online gate, capture and finish reasons."""

    def run(self, prompt: str, max_new_tokens: int,
            steer: Optional[Tuple[int, np.ndarray, float]] = None,
            gate: Optional[Tuple[int, np.ndarray, float]] = None,
            prompt_layers: Iterable[int] = (), token_layers: Iterable[int] = (),
            tail: int = 512) -> Dict:
        """
        Args:
            steer: (layer, unit direction, alpha) or None.
            gate: (layer, detector direction, threshold) or None. With a gate
                the push happens only if the score is above the threshold.
            prompt_layers: layers whose last-prompt-token activation is kept
                (before any push).
            token_layers: layers whose generated-token activations are kept
                (after the push), up to the last `tail` tokens.

        Returns:
            text, fired, score, finish_reason, n_prompt_tokens, n_new_tokens,
            ids, prompt_activations {layer: vector}, token_activations
            {layer: (n, dim)}.
        """
        if gate and steer and gate[0] > steer[0]:
            raise ValueError("The detector cannot sit deeper than the push: it would read an "
                             "activation the push already changed.")
        self._plan = {"steer": steer, "gate": gate, "prompt": set(prompt_layers),
                      "token": set(token_layers)}
        self._score, self._fired = None, gate is None
        self._prompt_acts: Dict[int, np.ndarray] = {}
        self._token_acts = {l: deque(maxlen=tail) for l in self._plan["token"]}
        layers = set(prompt_layers) | set(token_layers)
        layers |= {x[0] for x in (steer, gate) if x}
        self._register_hooks(sorted(layers))
        self._active = True
        try:
            text, n_prompt = self._generate(prompt, max_new_tokens)
        finally:
            self._active = False
            self._remove_hooks()
        gen = self.last_generation
        return {
            "text": text, "score": self._score,
            "fired": None if gate is None else bool(self._fired),
            "steered": bool(steer is not None and self._fired),
            "finish_reason": finish_reason(gen["ids"], _eos_ids(self.model, self.tokenizer),
                                           gen["budget"], self.reasoning_ids,
                                           gen["opened_in_prompt"]),
            "n_prompt_tokens": n_prompt, "n_new_tokens": len(gen["ids"]), "ids": gen["ids"],
            "prompt_activations": self._prompt_acts,
            "token_activations": {l: np.stack(v) if v else np.zeros((0, 0), np.float16)
                                  for l, v in self._token_acts.items()},
        }

    @staticmethod
    def _to_numpy(vec) -> np.ndarray:
        v = vec.detach().float().cpu().numpy()
        # float16 loses nothing for the pilot's models; keep float32 when a
        # value would overflow it.
        return v.astype(np.float16) if np.abs(v).max(initial=0) < 6e4 else v

    def _make_hook(self, layer_idx: int):
        def hook(module, inputs, output):
            if not self._active:
                return output
            hidden = output[0] if isinstance(output, tuple) else output
            plan, first = self._plan, layer_idx not in self._seen
            self._seen.add(layer_idx)
            if first and layer_idx in plan["prompt"]:
                self._prompt_acts[layer_idx] = self._to_numpy(hidden[0, -1, :])
            gate, steer = plan["gate"], plan["steer"]
            if first and gate is not None and gate[0] == layer_idx:
                # float32 throughout: rounding the detector to the model's
                # half precision could flip prompts near the threshold.
                w = torch.as_tensor(np.asarray(gate[1], np.float32), device=hidden.device)
                self._score = float(hidden[0, -1, :].float() @ w)
                self._fired = self._score > gate[2]
            if steer is not None and steer[0] == layer_idx and self._fired and steer[2] != 0.0:
                vec = self._tensor("steer", layer_idx, steer[1], hidden)
                hidden[:, -1, :] += steer[2] * vec
            if not first and layer_idx in plan["token"]:
                self._token_acts[layer_idx].append(self._to_numpy(hidden[0, -1, :]))
            return output                       # modified in place
        return hook
