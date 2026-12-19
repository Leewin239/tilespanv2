# Adapted from TileScale GEMM patterns. See third_party/LICENSE.TileScale.
import tilelang
import tilelang.language as T


@tilelang.jit(compile_once=True)
def planned_gemm_kernel(M, N, K, block_M, block_N, block_K, threads,
                        group_size_m, stages, grid_ctas, tma_output=False):
    """Independent compute launch after collective completion.

    Smaller shared-memory footprints permit multiple compute CTAs per SM.
    No in-kernel communication wait or communication CTA reservation is used.
    """
    rows = M // block_M
    columns = N // block_N
    total = rows * columns
    full_rows = rows // group_size_m * group_size_m
    tail_rows = max(rows - full_rows, 1)

    @T.prim_func
    def main(A: T.Tensor((M, K), T.bfloat16),
             B: T.Tensor((K, N), T.bfloat16),
             C: T.Tensor((M, N), T.bfloat16)):
        with T.Kernel(grid_ctas, threads=threads) as bid:
            with T.sm_specialize_scope(auto_ws=True):
                a = T.alloc_shared((block_M, block_K), T.bfloat16)
                b = T.alloc_shared((block_K, block_N), T.bfloat16)
                acc = T.alloc_fragment((block_M, block_N), T.float32)
                if tma_output:
                    out = T.alloc_shared((block_M, block_N), T.bfloat16)
                for wave in T.serial(T.ceildiv(total, grid_ctas)):
                    tile = bid + wave * grid_ctas
                    if tile < total:
                        remainder = tile - full_rows * columns
                        row = T.if_then_else(tile < full_rows * columns,
                            group_size_m * (tile // (group_size_m * columns)) + tile % group_size_m,
                            full_rows + remainder % tail_rows)
                        column = T.if_then_else(tile < full_rows * columns,
                            tile % (group_size_m * columns) // group_size_m, remainder // tail_rows)
                        T.clear(acc)
                        for k in T.Pipelined(K // block_K, num_stages=stages):
                            T.copy(A[row * block_M, k * block_K], a)
                            T.copy(B[k * block_K, column * block_N], b)
                            T.gemm(a, b, acc)
                        if tma_output:
                            T.copy(acc, out)
                            T.sync_threads(0, threads)
                            T.fence_proxy_async()
                            T.tma_copy(out, C[row * block_M : (row + 1) * block_M,
                                              column * block_N : (column + 1) * block_N],
                                       leader_thread_extent=threads)
                            T.tma_store_wait(0, False)
                            T.sync_threads(0, threads)
                        else:
                            T.copy(acc, C[row * block_M, column * block_N])
    return main
