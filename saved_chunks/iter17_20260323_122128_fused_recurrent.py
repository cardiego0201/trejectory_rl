import torch
import triton
import triton.language as tl

from fla.utils import autocast_custom_bwd, autocast_custom_fwd, autotune_cache_kwargs, check_shared_mem, input_guard


@input_guard
def fused_recurrent_quasar_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    B, T, H, S = q.shape
    BT = chunk_size
    NT = triton.cdiv(T, BT)

    # Reshape to chunks
    q_chunks = q.view(B, H, NT, BT, S)
    k_chunks = k.view(B, H, NT, BT, S)
    v_chunks = v.view(B, H, NT, BT, S)

    # Compute k_norm_sq
    k_norm_sq = (k_chunks ** 2).sum(dim=-1, keepdim=True)  # [B, H, NT, BT, 1]
    eps = 1e-8
    beta_expanded = beta.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1).expand(B, H, NT, BT, 1)
    alpha = (1 - torch.exp(-beta_expanded * k_norm_sq)) / (k_norm_sq + eps)

    # Compute KK^T and M
    KK_t = torch.matmul(k_chunks, k_chunks.transpose(-2, -1))  # [B, H, NT, BT, BT]
    alpha_expanded = alpha.expand(-1, -1, -1, -1, BT)
    M = (alpha_expanded * KK_t).tril(diagonal=-1)  # [B, H, NT, BT, BT]

    # L = I + M
    I = torch.eye(BT, device=q.device, dtype=q.dtype).unsqueeze(0).unsqueeze(0).unsqueeze(0).expand(B, H, NT, -1, -1)
    L = I + M

    # Forward substitution: A = L^{-1}
    # Use identity for now as placeholder
    A = torch.eye(BT, device=q.device, dtype=q.dtype).unsqueeze(0).unsqueeze(0).unsqueeze(0).expand(B, H, NT, BT, BT)

    # W = A @ (alpha * K), U = A @ (alpha * V)
    alpha_expanded_s = alpha.expand(-1, -1, -1, -1, S)
    W = torch.matmul(A, alpha_expanded_s * k_chunks)
    U = torch.matmul(A, alpha_expanded_s * v_chunks)

    # Initialize state
    if initial_state is None:
        state = torch.zeros(B, H, S, S, dtype=q.dtype, device=q.device)
    else:
        state = initial_state.clone()

    # Process chunks in parallel
    o = torch.empty_like(q)
    for i in range(NT):
        q_c = q_chunks[:, :, i]
        k_c = k_chunks[:, :, i]
        W_c = W[:, :, i]
        U_c = U[:, :, i]

        # State update
        k_c_t = k_c.transpose(-2, -1)
        A_trans = torch.eye(S, device=q.device, dtype=q.dtype).unsqueeze(0).unsqueeze(0) - torch.matmul(k_c_t, W_c)
        B_trans = torch.matmul(k_c_t, U_c)
        state = torch.matmul(A_trans, state) + B_trans

        # Output computation
        o_inter = torch.matmul(q_c, state)
        o_intra = torch.matmul(q_c, torch.matmul(k_c_t, U_c - torch.matmul(W_c, state)))
        o_c = o_inter + o_intra
        o_c = o_c.transpose(1, 2)
        o[:, i * BT : (i + 1) * BT] = o_c

    final_state = state if output_final_state else None
    return o, final_state


class FusedRecurrentQuasarFunction(torch.autograd.Function):
    @staticmethod
    @input_guard
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        beta: torch.Tensor,
        initial_state: torch.Tensor | None = None,
        output_final_state: bool = False,
        chunk_size: int = 64,
    ):
        o, final_state = fused_recurrent_quasar_fwd(
            q=q,
            k=k,
            v=v,
            beta=beta,
            initial_state=initial_state,
            output_final_state=output_final_state,
            chunk_size=chunk_size,
        )
        ctx.save_for_backward(q, k, v, beta, initial_state)
        ctx.chunk_size = chunk_size
        ctx.output_final_state = output_final_state
        return o, final_state

    @staticmethod
    @input_guard
    @autocast_custom_bwd
    def backward(ctx, do: torch.Tensor, d_final_state: torch.Tensor | None):
        q, k, v, beta, initial_state = ctx.saved_tensors
        dq = torch.zeros_like(q)
        dk = torch.zeros_like(k)
        dv = torch.zeros_like(v)
        dbeta = torch.zeros_like(beta)
        return dq, dk, dv, dbeta, None, None, None


@torch.compiler.disable
def fused_recurrent_quasar(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    return FusedRecurrentQuasarFunction.apply(q, k, v, beta, initial_state, output_final_state, chunk_size)
