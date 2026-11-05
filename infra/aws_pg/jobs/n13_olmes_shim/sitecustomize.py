"""N13 R0 compatibility shim for olmes 5a51f502 on its own pins, vllm 0.11.0 and lm_eval 0.4.3 (studies/next/07_PICKS/N13_SPEC.md A18 (b)).

lm_eval 0.4.3 calls LLM.generate(prompt_token_ids=ids, ...); vLLM 0.11.0's LLM.generate has no such parameter. The shim converts that call
to LLM.generate([TokensPrompt(prompt_token_ids=x) for x in ids], ...), the conversion vLLM made itself through v0.10.1
(LLM._convert_v1_inputs), and passes every other argument through unchanged. A call without prompt_token_ids is not touched.

Python imports sitecustomize at start-up. n13_known puts this file's directory first on PYTHONPATH and sets N13_VLLM_SHIM_LOG only in the
olmes subprocess's environment, so the olmes processes import vllm and install the shim; every other process finds nothing to do.
Each converted call appends one line to the N13_VLLM_SHIM_LOG file; n13_known writes the count into out/r0_known/metrics.json.
No olmes or lm_eval file is edited. Fail-loud: no try/except.
"""
import json
import os
import sys


def install(llm_cls, tokens_prompt, log_path):
    orig = llm_cls.generate

    def generate(self, *args, prompt_token_ids=None, **kwargs):
        if prompt_token_ids is None:
            return orig(self, *args, **kwargs)
        assert not args and "prompts" not in kwargs, "both prompts and prompt_token_ids given"
        assert isinstance(prompt_token_ids, list) and all(isinstance(x, list) for x in prompt_token_ids), type(prompt_token_ids)
        prompts = [tokens_prompt(prompt_token_ids=x) for x in prompt_token_ids]
        with open(log_path, "a") as f:
            f.write(json.dumps({"pid": os.getpid(), "n_prompts": len(prompts)}) + "\n")
        return orig(self, prompts, **kwargs)

    llm_cls.generate = generate
    print(f"N13 vLLM shim installed: {llm_cls.__module__}.{llm_cls.__qualname__}.generate converts prompt_token_ids (pid {os.getpid()})",
          file=sys.stderr, flush=True)


if os.environ.get("N13_VLLM_SHIM_LOG"):
    from vllm import LLM
    from vllm.inputs import TokensPrompt
    install(LLM, TokensPrompt, os.environ["N13_VLLM_SHIM_LOG"])
