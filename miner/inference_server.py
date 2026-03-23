#!/usr/bin/env python3
# The MIT License (MIT)
# Copyright 2026 SILX INC
#
# Miner Inference Server for QUASAR Inference Verification Subnet
#
# This server exposes the required inference interface for validators:
#   inference(prompt, gen_len, logits_at_steps) → {tokens, captured_logits_multi, elapsed_sec}

"""
╔══════════════════════════════════════════════════════════════════════════════╗
║              QUASAR MINER - INFERENCE SERVER                                 ║
╠══════════════════════════════════════════════════════════════════════════════╣
║                                                                              ║
║  This server must be exposed by miner Docker containers.                     ║
║                                                                              ║
║  REQUIRED INTERFACE:                                                         ║
║  POST /inference                                                             ║
║  Request:                                                                    ║
║    {                                                                         ║
║      "prompt": [token_ids...],           // List of input token IDs          ║
║      "gen_len": int,                     // Number of tokens to generate     ║
║      "logits_at_step": int,              // Legacy single step (1-indexed)   ║
║      "logits_at_steps": [int, int, ...]  // Multi-step capture (1-indexed)   ║
║    }                                                                         ║
║                                                                              ║
║  Response:                                                                   ║
║    {                                                                         ║
║      "tokens": [generated_ids...],                                           ║
║      "captured_logits": [floats...],              // Legacy (first step)     ║
║      "captured_logits_multi": {step: [floats]},   // All requested steps     ║
║      "elapsed_sec": float                                                    ║
║    }                                                                         ║
║                                                                              ║
║  Validators compare captured_logits_multi against a reference model using    ║
║  cosine similarity + max absolute difference for verification.               ║
║                                                                              ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import os
import time
import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Dict, List, Optional
from contextlib import asynccontextmanager


# ╔════════════════════════════════════════════════════════════════════════════╗
# ║ CONFIGURATION                                                              ║
# ╚════════════════════════════════════════════════════════════════════════════╝

# Model configuration
MODEL_NAME = os.environ.get("MODEL_NAME", "Qwen/Qwen2.5-0.5B-Instruct")
DEVICE = os.environ.get("DEVICE", "cuda" if torch.cuda.is_available() else "cpu")

# TFLA inference dtype selection:
# - bfloat16: preferred on Ampere+ (RTX 3090+, A100, H100, RTX 5090)
#   → better numerical range, same throughput as float16, no overflow
# - float16: fallback for older GPUs (Volta, Pascal)
# - float32: CPU inference only
def _select_dtype() -> torch.dtype:
    if DEVICE != "cuda":
        return torch.float32
    # Prefer bfloat16 on sm_80+ (Ampere and newer, including Blackwell sm_120)
    if torch.cuda.is_available():
        major = torch.cuda.get_device_capability()[0]
        if major >= 8:  # Ampere (sm_80) and newer
            return torch.bfloat16
    return torch.float16

DTYPE = _select_dtype()

# Server configuration
HOST = os.environ.get("HOST", "0.0.0.0")
PORT = int(os.environ.get("PORT", 8000))


# ╔════════════════════════════════════════════════════════════════════════════╗
# ║ MODEL LOADING                                                              ║
# ╚════════════════════════════════════════════════════════════════════════════╝

# Global model and tokenizer
model = None
tokenizer = None


def load_model():
    """Load the model and tokenizer with memory optimizations."""
    global model, tokenizer
    
    from transformers import AutoModelForCausalLM, AutoTokenizer
    
    print(f"Loading model: {MODEL_NAME}")
    print(f"Device: {DEVICE}, dtype: {DTYPE}")
    
    # Load tokenizer first (lightweight)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    
    # Memory-efficient loading options
    load_kwargs = {
        "trust_remote_code": True,
        "low_cpu_mem_usage": True,  # Reduces peak memory during loading
    }

    if DEVICE == "cpu":
        # For CPU, use float32 and no device_map
        load_kwargs["torch_dtype"] = torch.float32
        load_kwargs["device_map"] = None
    else:
        # For CUDA: use BF16 on Ampere+, FP16 on older GPUs
        load_kwargs["torch_dtype"] = DTYPE
        load_kwargs["device_map"] = "auto"

        # Enable Flash Attention 2 for faster inference on Ampere+ GPUs
        # This significantly reduces memory usage and increases throughput for
        # long-context inference matching TFLA's long-sequence focus
        try:
            load_kwargs["attn_implementation"] = "flash_attention_2"
            print(f"[INFERENCE] Flash Attention 2 enabled")
        except Exception:
            # flash_attention_2 not available — fall back to sdpa
            try:
                load_kwargs["attn_implementation"] = "sdpa"
                print(f"[INFERENCE] Using scaled_dot_product_attention (sdpa)")
            except Exception:
                print(f"[INFERENCE] Using default attention implementation")

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        **load_kwargs
    )

    if DEVICE == "cpu" or not hasattr(model, 'hf_device_map'):
        model = model.to(DEVICE)

    model.eval()

    # Enable KV cache
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = True

    # Apply torch.compile for additional throughput on CUDA (PyTorch 2.x+)
    # This JIT-compiles the forward pass for reduced kernel launch overhead
    use_compile = os.environ.get("USE_TORCH_COMPILE", "auto").lower()
    if DEVICE == "cuda" and use_compile != "false":
        try:
            # Use "reduce-overhead" mode — optimal for repeated same-shape inference
            model = torch.compile(model, mode="reduce-overhead", fullgraph=False)
            print(f"[INFERENCE] torch.compile enabled (mode=reduce-overhead)")
        except Exception as e:
            print(f"[INFERENCE] torch.compile not available: {e}")

    print(f"Model loaded successfully | dtype={DTYPE} | device={DEVICE}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters() if not hasattr(p, '_is_compiled')):,}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan handler for model loading."""
    load_model()
    yield


# ╔════════════════════════════════════════════════════════════════════════════╗
# ║ API MODELS                                                                 ║
# ╚════════════════════════════════════════════════════════════════════════════╝

class InferenceRequest(BaseModel):
    """Request model for inference endpoint."""
    prompt: List[int]
    gen_len: int
    logits_at_step: int  # Legacy single-step capture (1-indexed)
    logits_at_steps: Optional[List[int]] = None  # Multi-step capture (1-indexed)


class InferenceResponse(BaseModel):
    """Response model for inference endpoint."""
    tokens: List[int]
    captured_logits: Optional[List[float]] = None  # Legacy: logits at first captured step
    captured_logits_multi: Optional[Dict[int, List[float]]] = None  # All captured steps
    elapsed_sec: float


class HealthResponse(BaseModel):
    """Response model for health endpoint."""
    status: str
    model_name: str
    device: str
    dtype: str


# ╔════════════════════════════════════════════════════════════════════════════╗
# ║ FASTAPI APP                                                                ║
# ╚════════════════════════════════════════════════════════════════════════════╝

app = FastAPI(
    title="QUASAR Miner Inference Server",
    description="Inference server for QUASAR subnet miners",
    version="1.0.0",
    lifespan=lifespan
)


@app.get("/health", response_model=HealthResponse)
async def health():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy" if model is not None else "loading",
        model_name=MODEL_NAME,
        device=DEVICE,
        dtype=str(DTYPE)
    )


@app.post("/inference", response_model=InferenceResponse)
async def inference(request: InferenceRequest):
    """
    Run inference and capture logits at a specific step.
    
    This is the core endpoint that validators call to evaluate miners.
    The logits at logits_at_step are compared against the reference model.
    """
    global model, tokenizer
    
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        device = next(model.parameters()).device
        input_ids = torch.tensor([request.prompt], device=device)
        
        capture_set = set(request.logits_at_steps or [request.logits_at_step])

        generated_tokens = []
        captured_logits = None
        captured_logits_multi: Dict[int, List[float]] = {}
        past_key_values = None
        
        start_time = time.perf_counter()
        
        with torch.no_grad():
            outputs = model(input_ids, use_cache=True)
            past_key_values = outputs.past_key_values
            next_token_logits = outputs.logits[:, -1, :]
            
            for step in range(request.gen_len):
                step_1indexed = step + 1
                if step_1indexed in capture_set:
                    logits_list = next_token_logits[0].cpu().float().tolist()
                    captured_logits_multi[step_1indexed] = logits_list
                    if captured_logits is None:
                        captured_logits = logits_list
                
                next_token = next_token_logits.argmax(dim=-1)
                generated_tokens.append(next_token.item())
                
                outputs = model(
                    next_token.unsqueeze(0),
                    past_key_values=past_key_values,
                    use_cache=True
                )
                past_key_values = outputs.past_key_values
                next_token_logits = outputs.logits[:, -1, :]
        
        elapsed_sec = time.perf_counter() - start_time
        
        return InferenceResponse(
            tokens=generated_tokens,
            captured_logits=captured_logits,
            captured_logits_multi=captured_logits_multi,
            elapsed_sec=elapsed_sec
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/model_info")
async def model_info():
    """Get model information."""
    global model, tokenizer
    
    if model is None or tokenizer is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    return {
        "model_name": MODEL_NAME,
        "vocab_size": len(tokenizer),
        "device": DEVICE,
        "dtype": str(DTYPE),
        "model_config": {
            "hidden_size": getattr(model.config, "hidden_size", None),
            "num_hidden_layers": getattr(model.config, "num_hidden_layers", None),
            "num_attention_heads": getattr(model.config, "num_attention_heads", None),
        }
    }


# ╔════════════════════════════════════════════════════════════════════════════╗
# ║ MAIN                                                                       ║
# ╚════════════════════════════════════════════════════════════════════════════╝

if __name__ == "__main__":
    print("Starting QUASAR Miner Inference Server")
    print(f"Model: {MODEL_NAME}")
    print(f"Host: {HOST}:{PORT}")
    
    uvicorn.run(app, host=HOST, port=PORT)
