#!/usr/bin/env python3
"""RKLLM 最小命令行对话脚本：Python ctypes 直连 librkllmrt.so（NPU 推理）

用法:
    python3 scripts/rkllm_chat.py "你好，请用一句话介绍你自己"
    python3 scripts/rkllm_chat.py        # 进入交互模式，/exit 退出

可选环境变量:
    RKLLM_CTX       上下文长度（默认 2048，与模型文件一致）
    RKLLM_MAX_NEW   最大生成 token 数（默认 256）
    RKLLM_THREADS   CPU 线程数（默认 4，只用 4 颗 A72 大核 CPU4~7）

结构体布局对应 rknn-llm release-v1.3.1 的 rkllm.h
"""
import ctypes
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIB_PATH = os.path.join(ROOT, "runtime", "librkllmrt.so")
MODEL_PATH = os.path.join(ROOT, "models", "Qwen3.5-2B-w4a16-2-2048.rkllm")

# ---------- 与 rkllm.h 一一对应的结构体 ----------

RKLLM_RUN_NORMAL, RKLLM_RUN_WAITING, RKLLM_RUN_FINISH, RKLLM_RUN_ERROR = 0, 1, 2, 3
RKLLM_INPUT_PROMPT = 0
RKLLM_INFER_GENERATE = 0

RKLLM_Handle_t = ctypes.c_void_p


class RKLLMExtendParam(ctypes.Structure):
    _fields_ = [
        ("base_domain_id", ctypes.c_int32),
        ("embed_flash", ctypes.c_int8),
        ("enabled_cpus_num", ctypes.c_int8),
        ("enabled_cpus_mask", ctypes.c_uint32),
        ("n_batch", ctypes.c_uint8),
        ("use_cross_attn", ctypes.c_int8),
        ("reserved", ctypes.c_uint8 * 104),
    ]


class RKLLMParam(ctypes.Structure):
    _fields_ = [
        ("model_path", ctypes.c_char_p),
        ("max_context_len", ctypes.c_int32),
        ("max_new_tokens", ctypes.c_int32),
        ("top_k", ctypes.c_int32),
        ("n_keep", ctypes.c_int32),
        ("top_p", ctypes.c_float),
        ("temperature", ctypes.c_float),
        ("repeat_penalty", ctypes.c_float),
        ("frequency_penalty", ctypes.c_float),
        ("presence_penalty", ctypes.c_float),
        ("mirostat", ctypes.c_int32),
        ("mirostat_tau", ctypes.c_float),
        ("mirostat_eta", ctypes.c_float),
        ("skip_special_token", ctypes.c_bool),
        ("ignore_eos_token", ctypes.c_bool),
        ("is_async", ctypes.c_bool),
        ("extend_param", RKLLMExtendParam),
    ]


class RKLLMLoraParam(ctypes.Structure):
    _fields_ = [("lora_adapter_name", ctypes.c_char_p)]


class RKLLMPromptCacheParam(ctypes.Structure):
    _fields_ = [("save_prompt_cache", ctypes.c_int), ("prompt_cache_path", ctypes.c_char_p)]


class RKLLMSamplingParam(ctypes.Structure):
    _fields_ = [
        ("top_k", ctypes.c_int32),
        ("top_p", ctypes.c_float),
        ("temperature", ctypes.c_float),
        ("repeat_penalty", ctypes.c_float),
        ("frequency_penalty", ctypes.c_float),
        ("presence_penalty", ctypes.c_float),
        ("mirostat", ctypes.c_int32),
        ("mirostat_tau", ctypes.c_float),
        ("mirostat_eta", ctypes.c_float),
    ]


class RKLLMInferParam(ctypes.Structure):
    _fields_ = [
        ("mode", ctypes.c_int),
        ("lora_params", ctypes.POINTER(RKLLMLoraParam)),
        ("prompt_cache_params", ctypes.POINTER(RKLLMPromptCacheParam)),
        ("sampling_params", ctypes.POINTER(RKLLMSamplingParam)),
        ("keep_history", ctypes.c_int),
        ("max_new_tokens", ctypes.c_int32),
    ]


class RKLLMPerfStat(ctypes.Structure):
    _fields_ = [
        ("prefill_time_ms", ctypes.c_float),
        ("prefill_tokens", ctypes.c_int),
        ("generate_time_ms", ctypes.c_float),
        ("generate_tokens", ctypes.c_int),
        ("memory_usage_mb", ctypes.c_float),
    ]


class RKLLMResultLastHiddenLayer(ctypes.Structure):
    _fields_ = [
        ("hidden_states", ctypes.POINTER(ctypes.c_float)),
        ("embd_size", ctypes.c_int),
        ("num_tokens", ctypes.c_int),
    ]


class RKLLMResultLogits(ctypes.Structure):
    _fields_ = [
        ("logits", ctypes.POINTER(ctypes.c_float)),
        ("vocab_size", ctypes.c_int),
        ("num_tokens", ctypes.c_int),
    ]


class RKLLMResult(ctypes.Structure):
    _fields_ = [
        ("text", ctypes.c_char_p),
        ("token_id", ctypes.c_int32),
        ("last_hidden_layer", RKLLMResultLastHiddenLayer),
        ("logits", RKLLMResultLogits),
        ("perf", RKLLMPerfStat),
    ]


class RKLLMEmbedInput(ctypes.Structure):
    _fields_ = [("embed", ctypes.POINTER(ctypes.c_float)), ("n_tokens", ctypes.c_size_t)]


class RKLLMTokenInput(ctypes.Structure):
    _fields_ = [("input_ids", ctypes.POINTER(ctypes.c_int32)), ("n_tokens", ctypes.c_size_t)]


class RKLLMInputUnion(ctypes.Union):
    _fields_ = [
        ("prompt_input", ctypes.c_char_p),
        ("embed_input", RKLLMEmbedInput),
        ("token_input", RKLLMTokenInput),
    ]


class RKLLMInput(ctypes.Structure):
    _anonymous_ = ("input_data",)
    _fields_ = [
        ("role", ctypes.c_char_p),
        ("enable_thinking", ctypes.c_bool),
        ("input_type", ctypes.c_int),
        ("input_data", RKLLMInputUnion),
    ]


RESULT_CB = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(RKLLMResult), ctypes.c_void_p, ctypes.c_int)


class RKLLMCallback(ctypes.Structure):
    _fields_ = [
        ("result_callback", RESULT_CB),
        ("result_userdata", ctypes.c_void_p),
        ("tokenizer_callback", ctypes.c_void_p),
        ("tokenizer_userdata", ctypes.c_void_p),
        ("embed_callback", ctypes.c_void_p),
        ("embed_userdata", ctypes.c_void_p),
    ]


# ---------- 对话模板（Qwen3.5 / ChatML，关闭思考模式） ----------

SYSTEM_PROMPT = b"<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
USER_PREFIX = b"<|im_start|>user\n"
# 模板在 enable_thinking=false 时会插入空 think 段，这里显式写上，避免模型自己进入思考
ASSISTANT_POSTFIX = b"<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

STATE = {"parts": [], "ttft": None, "t0": 0.0, "perf": None}


def _on_result(result, _userdata, state):
    """运行时每生成一个 token 回调一次；FINISH 时携带性能统计"""
    if state == RKLLM_RUN_NORMAL:
        if STATE["ttft"] is None:
            STATE["ttft"] = time.time() - STATE["t0"]
        t = result.contents.text
        if t:
            s = t.decode("utf-8", "replace")
            STATE["parts"].append(s)
            sys.stdout.write(s)
            sys.stdout.flush()
    elif state == RKLLM_RUN_FINISH:
        p = result.contents.perf
        STATE["perf"] = {
            "prefill_ms": p.prefill_time_ms,
            "prefill_tokens": p.prefill_tokens,
            "gen_ms": p.generate_time_ms,
            "gen_tokens": p.generate_tokens,
            "mem_mb": p.memory_usage_mb,
        }
    elif state == RKLLM_RUN_ERROR:
        sys.stdout.write("\n[RKLLM 推理出错]\n")
    return 0


_RESULT_CB = RESULT_CB(_on_result)  # 全局持有引用，避免被 GC


def load_lib():
    lib = ctypes.CDLL(LIB_PATH)
    lib.rkllm_init.argtypes = [ctypes.POINTER(RKLLM_Handle_t), ctypes.POINTER(RKLLMParam), ctypes.POINTER(RKLLMCallback)]
    lib.rkllm_init.restype = ctypes.c_int
    lib.rkllm_run.argtypes = [RKLLM_Handle_t, ctypes.POINTER(RKLLMInput), ctypes.POINTER(RKLLMInferParam), ctypes.c_void_p]
    lib.rkllm_run.restype = ctypes.c_int
    lib.rkllm_destroy.argtypes = [RKLLM_Handle_t]
    lib.rkllm_destroy.restype = ctypes.c_int
    lib.rkllm_set_chat_template.argtypes = [RKLLM_Handle_t, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p]
    lib.rkllm_set_chat_template.restype = ctypes.c_int
    return lib


def init_model(lib):
    n_threads = max(1, min(8, int(os.environ.get("RKLLM_THREADS", "4"))))
    # 优先用 4 颗 A72 大核（CPU4~7）；超过 4 线程再带上小核 CPU0~3
    cpu_mask = 0
    for i in range(min(n_threads, 4)):
        cpu_mask |= 1 << (4 + i)
    if n_threads > 4:
        cpu_mask |= (1 << (n_threads - 4)) - 1

    param = RKLLMParam()
    ctypes.memset(ctypes.byref(param), 0, ctypes.sizeof(param))
    param.model_path = MODEL_PATH.encode()
    param.max_context_len = int(os.environ.get("RKLLM_CTX", "2048"))
    param.max_new_tokens = int(os.environ.get("RKLLM_MAX_NEW", "256"))
    param.top_k = 1
    param.n_keep = -1
    param.top_p = 0.9
    param.temperature = 0.7
    param.repeat_penalty = 1.1
    param.skip_special_token = True
    param.extend_param.embed_flash = 1
    param.extend_param.enabled_cpus_num = n_threads
    param.extend_param.enabled_cpus_mask = cpu_mask
    param.extend_param.n_batch = 1
    param.extend_param.use_cross_attn = 0

    handle = RKLLM_Handle_t()
    callback = RKLLMCallback()
    callback.result_callback = _RESULT_CB

    t0 = time.time()
    ret = lib.rkllm_init(ctypes.byref(handle), ctypes.byref(param), ctypes.byref(callback))
    print("[rkllm_init] ret=%d, 耗时 %.2fs, 线程数=%d, CPU mask=0x%x" % (ret, time.time() - t0, n_threads, cpu_mask))
    if ret != 0:
        raise SystemExit("rkllm_init 失败，检查模型文件与运行时版本")
    lib.rkllm_set_chat_template(handle, SYSTEM_PROMPT, USER_PREFIX, ASSISTANT_POSTFIX)
    return handle, callback


def ask(lib, handle, text):
    STATE.update({"parts": [], "ttft": None, "perf": None})
    inp = RKLLMInput()
    inp.role = b"user"
    inp.enable_thinking = False
    inp.input_type = RKLLM_INPUT_PROMPT
    inp.prompt_input = text.encode("utf-8")

    infer = RKLLMInferParam()
    ctypes.memset(ctypes.byref(infer), 0, ctypes.sizeof(infer))
    infer.mode = RKLLM_INFER_GENERATE
    infer.keep_history = 0

    STATE["t0"] = time.time()
    ret = lib.rkllm_run(handle, ctypes.byref(inp), ctypes.byref(infer), None)
    total = time.time() - STATE["t0"]
    print()
    if ret != 0:
        print("[rkllm_run] ret=%d 出错" % ret)
        return
    p = STATE["perf"] or {}
    pf_ms, pf_tok = p.get("prefill_ms", 0.0), p.get("prefill_tokens", 0)
    gen_ms, gen_tok = p.get("gen_ms", 0.0), p.get("gen_tokens", 0)
    pf_tps = pf_tok / (pf_ms / 1000.0) if pf_ms else 0.0
    gen_tps = gen_tok / (gen_ms / 1000.0) if gen_ms else 0.0
    ttft = STATE["ttft"] if STATE["ttft"] is not None else -1.0
    print(
        "[RKLLM/NPU] 首token %.2fs | prefill %.2f t/s (%d tok) | decode %.2f t/s (%d tok) | 内存 %.0f MB | 总耗时 %.2fs"
        % (ttft, pf_tps, pf_tok, gen_tps, gen_tok, p.get("mem_mb", -1.0), total)
    )


def main():
    if not os.path.exists(LIB_PATH):
        raise SystemExit("找不到运行时: %s" % LIB_PATH)
    if not os.path.exists(MODEL_PATH):
        raise SystemExit("找不到模型: %s" % MODEL_PATH)

    lib = load_lib()
    handle, _cb = init_model(lib)
    try:
        if len(sys.argv) > 1:
            ask(lib, handle, " ".join(sys.argv[1:]))
        else:
            print("进入交互模式，输入 /exit 退出")
            while True:
                try:
                    text = input("\n你> ").strip()
                except EOFError:
                    break
                if not text:
                    continue
                if text in ("/exit", "/quit"):
                    break
                ask(lib, handle, text)
    finally:
        lib.rkllm_destroy(handle)


if __name__ == "__main__":
    main()
