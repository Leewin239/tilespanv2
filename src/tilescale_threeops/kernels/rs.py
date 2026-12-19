# Adapted from TileScale. See third_party/LICENSE.TileScale.
import tilelang
import tilelang.language as T
from tilelang.carver.arch import driver

@tilelang.jit(
    compile_once=True,
)
def gemm_rs_specialized_kernel(
    M,
    N,
    K,
    num_ranks,
    block_M: int,
    block_N: int,
    block_K: int,
    threads: int,
    group_size_m: int,
    pipeline_stages: int,
    use_tma_epilogue: bool,
    dtype=T.bfloat16,
    grid_ctas: int = 80,
    weight_nk: bool = False,
    single_tile_epilogue: bool = False,
    local_first: bool = False,
    paired_store: bool = False,
    owner_major: bool = False,
    defer_store_wait: bool = False,
    owner_offset: int = 0,
    warp_specialized: bool = False,
):
    sm_num = grid_ctas
    K_per_rank = K // num_ranks
    weight_shape = (N, K_per_rank) if weight_nk else (K_per_rank, N)
    weight_tile = (block_N, block_K) if weight_nk else (block_K, block_N)
    M_per_rank = M // num_ranks
    m_blocks = T.ceildiv(M, block_M)
    n_blocks = T.ceildiv(N, block_N)
    k_blocks = T.ceildiv(K_per_rank, block_K)
    blocks_per_rank = m_blocks // num_ranks
    total_tiles = m_blocks * n_blocks
    waves = T.ceildiv(total_tiles, sm_num)
    accum_dtype = T.float32

    store_block_M = block_M if single_tile_epilogue else block_M // 2
    if single_tile_epilogue and not use_tma_epilogue:
        raise ValueError("single-tile RS epilogue requires TMA store-add")
    if paired_store and (single_tile_epilogue or not use_tma_epilogue):
        raise ValueError("paired RS stores require the two-tile TMA epilogue")
    if defer_store_wait and not (paired_store or single_tile_epilogue):
        raise ValueError("deferred RS writes require separate output slots or a full-tile epilogue")
    if warp_specialized and not single_tile_epilogue:
        raise ValueError("specialized RS currently requires full output tiles")

    def tile_coords(tile_id, local_rank):
        if owner_major:
            owner = (tile_id // (blocks_per_rank * n_blocks) + local_rank + owner_offset) % num_ranks
            within = tile_id % (blocks_per_rank * n_blocks)
            full = (blocks_per_rank // group_size_m) * group_size_m
            tail = T.max(blocks_per_rank - full, 1)
            grouped = within < full * n_blocks
            remainder = within - full * n_blocks
            row = T.if_then_else(grouped, group_size_m * (within // (group_size_m * n_blocks)) + within % group_size_m,
                                 full + remainder % tail)
            col = T.if_then_else(grouped, (within % (group_size_m * n_blocks)) // group_size_m, remainder // tail)
            return owner * blocks_per_rank + row, col
        rotation = ((local_rank + (0 if local_first else 1)) * blocks_per_rank * n_blocks) % total_tiles
        rotated = (tile_id + rotation) % total_tiles
        super_rows = (m_blocks // group_size_m) * group_size_m
        final_rows = m_blocks - super_rows
        final_rows_safe = T.max(final_rows, 1)
        super_tiles = group_size_m * n_blocks
        is_super_tile = rotated < super_rows * n_blocks
        remainder_id = rotated - super_rows * n_blocks

        by = T.if_then_else(
            is_super_tile,
            group_size_m * (rotated // super_tiles) + rotated % group_size_m,
            super_rows + remainder_id % final_rows_safe,
        )
        bx = T.if_then_else(
            is_super_tile,
            (rotated % super_tiles) // group_size_m,
            remainder_id // final_rows_safe,
        )
        return by, bx

    @T.macro
    def materialized_tile_coords(tile_id, local_rank):
        by_expr, bx_expr = tile_coords(tile_id, local_rank)
        by = T.alloc_var(T.int32)
        bx = T.alloc_var(T.int32)
        by = by_expr
        bx = bx_expr
        return by, bx

    if single_tile_epilogue:
        @T.prim_func
        def single_tile(
            A: T.Tensor((M, K_per_rank), dtype),
            B: T.Tensor(weight_shape, dtype),
            C: T.Tensor((M_per_rank, N), dtype),
        ):
            with T.Kernel(sm_num, threads=threads) as bid:
                local_rank = T.get_rank()
                with T.sm_specialize_scope(auto_ws=warp_specialized):
                    A_shared = T.alloc_shared((block_M, block_K), dtype)
                    B_shared = T.alloc_shared(weight_tile, dtype)
                    C_local = T.alloc_fragment((block_M, block_N), accum_dtype)
                    C_shared = T.alloc_shared((block_M, block_N), dtype)
                    for w in T.serial(waves):
                        tile_id = bid + w * sm_num
                        if tile_id < total_tiles:
                            by, bx = materialized_tile_coords(tile_id, local_rank)
                            dst_rank = by // blocks_per_rank
                            local_by = by - dst_rank * blocks_per_rank
                            T.clear(C_local)
                            for k in T.Pipelined(k_blocks, num_stages=pipeline_stages):
                                T.copy(A[by * block_M, k * block_K], A_shared)
                                if weight_nk:
                                    T.copy(B[bx * block_N, k * block_K], B_shared)
                                else:
                                    T.copy(B[k * block_K, bx * block_N], B_shared)
                                T.gemm(A_shared, B_shared, C_local, transpose_B=weight_nk)
                            if defer_store_wait:
                                T.tma_store_wait(0)
                                T.sync_threads(0, threads)
                            T.copy(C_local, C_shared)
                            T.sync_threads(0, threads)
                            T.atomic_add(
                                C[local_by * block_M : (local_by + 1) * block_M,
                                  bx * block_N : (bx + 1) * block_N],
                                C_shared, use_tma=True, tma_wait=not defer_store_wait,
                                tma_wait_complete=not defer_store_wait, dst_pe=dst_rank,
                            )
                            T.sync_threads(0, threads)
                    if defer_store_wait:
                        T.tma_store_wait(0, False)
        return single_tile

    @T.prim_func
    def main(
        A: T.Tensor((M, K_per_rank), dtype),
        B: T.Tensor(weight_shape, dtype),
        C: T.Tensor((M_per_rank, N), dtype),
    ):
        with T.Kernel(sm_num, threads=threads) as bid:
            local_rank = T.get_rank()
            A_shared_low = T.alloc_shared((store_block_M, block_K), dtype)
            A_shared_high = T.alloc_shared((store_block_M, block_K), dtype)
            B_shared = T.alloc_shared(weight_tile, dtype)
            C_local_low = T.alloc_fragment((store_block_M, block_N), accum_dtype)
            C_local_high = T.alloc_fragment((store_block_M, block_N), accum_dtype)
            C_shared = T.alloc_shared((store_block_M, block_N), dtype)
            if paired_store:
                C_shared_high = T.alloc_shared((store_block_M, block_N), dtype)

            for w in T.serial(waves):
                tile_id = bid + w * sm_num
                if tile_id < total_tiles:
                    by, bx = materialized_tile_coords(tile_id, local_rank)
                    dst_rank = by // blocks_per_rank
                    local_by = by - dst_rank * blocks_per_rank

                    T.clear(C_local_low)
                    T.clear(C_local_high)
                    for k in T.Pipelined(k_blocks, num_stages=pipeline_stages):
                        T.copy(A[by * block_M, k * block_K], A_shared_low)
                        T.copy(A[by * block_M + store_block_M, k * block_K], A_shared_high)
                        if weight_nk:
                            T.copy(B[bx * block_N, k * block_K], B_shared)
                        else:
                            T.copy(B[k * block_K, bx * block_N], B_shared)
                        T.gemm(A_shared_low, B_shared, C_local_low, transpose_B=weight_nk)
                        T.gemm(A_shared_high, B_shared, C_local_high, transpose_B=weight_nk)

                    # Fused reduce-scatter
                    if defer_store_wait:
                        T.tma_store_wait(1)
                        T.sync_threads(0, threads)
                    T.copy(C_local_low, C_shared)
                    T.sync_threads(0, threads)
                    if use_tma_epilogue:
                        # TMA store-add into peer C.
                        T.atomic_add(
                            C[
                                local_by * block_M : local_by * block_M + store_block_M,
                                bx * block_N : (bx + 1) * block_N,
                            ],
                            C_shared,
                            use_tma=True,
                            tma_wait=not paired_store,
                            tma_wait_complete=not paired_store,
                            dst_pe=dst_rank,
                        )
                    else:
                        # vectorized bf16x2 red.global.add.
                        tid = T.get_thread_binding()
                        for idx in T.serial(tid, store_block_M * block_N // 2, threads):
                            elem = idx * 2
                            T.atomic_addx2(
                                C[local_by * block_M + elem // block_N, bx * block_N + elem % block_N],
                                C_shared[elem // block_N, elem % block_N],
                                dst_pe=dst_rank,
                            )
                    T.sync_threads(0, threads)

                    if paired_store:
                        if defer_store_wait:
                            T.tma_store_wait(1)
                            T.sync_threads(0, threads)
                        T.copy(C_local_high, C_shared_high)
                    else:
                        T.copy(C_local_high, C_shared)
                    T.sync_threads(0, threads)
                    if use_tma_epilogue:
                        # TMA store-add into peer C.
                        T.atomic_add(
                            C[
                                local_by * block_M + store_block_M : local_by * block_M + block_M,
                                bx * block_N : (bx + 1) * block_N,
                            ],
                            C_shared_high if paired_store else C_shared,
                            use_tma=True,
                            tma_wait=not defer_store_wait,
                            tma_wait_complete=not defer_store_wait,
                            dst_pe=dst_rank,
                        )
                    else:
                        # vectorized bf16x2 red.global.add.
                        tid = T.get_thread_binding()
                        for idx in T.serial(tid, store_block_M * block_N // 2, threads):
                            elem = idx * 2
                            T.atomic_addx2(
                                C[local_by * block_M + store_block_M + elem // block_N, bx * block_N + elem % block_N],
                                C_shared[elem // block_N, elem % block_N],
                                dst_pe=dst_rank,
                            )
                    T.sync_threads(0, threads)

            if defer_store_wait:
                T.tma_store_wait(0, False)

    return main


@tilelang.jit(compile_once=True)
def gemm_rs_owner_initialize_kernel(
    M, N, K, num_ranks, block_M=128, block_N=256, block_K=64,
    threads=256, group_size_m=12, pipeline_stages=3, grid_ctas=132,
    cumulative_signals=False,
):
    """Owner publishes initialization before a peer may accumulate its tile.

    Each output tile is initialized exactly once by its owner. Other ranks
    wait for that publication, then use a remote TMA reduction store. This
    replaces the separate output clear without weakening visibility.
    """
    local_k = K // num_ranks
    local_m = M // num_ranks
    row_tiles = M // block_M
    columns = N // block_N
    local_tiles = (local_m // block_M) * columns
    total_tiles = row_tiles * columns

    @T.prim_func
    def main(
        A: T.Tensor((M, local_k), T.bfloat16),
        B: T.Tensor((local_k, N), T.bfloat16),
        C: T.Tensor((local_m, N), T.bfloat16),
        mcast_signal: T.Tensor((total_tiles,), T.uint32),
        local_signal: T.Tensor((total_tiles,), T.uint32),
        signal_target: T.uint32,
    ):
        with T.Kernel(grid_ctas, threads=threads) as bid:
            rank = T.get_rank()
            with T.sm_specialize_scope(auto_ws=True):
                a = T.alloc_shared((block_M, block_K), T.bfloat16)
                b = T.alloc_shared((block_K, block_N), T.bfloat16)
                acc = T.alloc_fragment((block_M, block_N), T.float32)
                out = T.alloc_shared((block_M, block_N), T.bfloat16)
                for wave in T.serial(T.ceildiv(total_tiles, grid_ctas)):
                    tile = bid + wave * grid_ctas
                    if tile < total_tiles:
                        owner = (tile // local_tiles + rank) % num_ranks
                        within = tile % local_tiles
                        local_row = within // columns
                        column = within % columns
                        global_row = owner * (local_m // block_M) + local_row
                        event = global_row * columns + column
                        T.clear(acc)
                        for k in T.Pipelined(local_k // block_K, num_stages=pipeline_stages):
                            T.copy(A[global_row * block_M, k * block_K], a)
                            T.copy(B[k * block_K, column * block_N], b)
                            T.gemm(a, b, acc)
                        T.copy(acc, out)
                        T.sync_threads(0, threads)
                        T.fence_proxy_async()
                        if owner == rank:
                            T.tma_copy(out, C[
                                local_row * block_M : (local_row + 1) * block_M,
                                column * block_N : (column + 1) * block_N],
                                leader_thread_extent=threads)
                            T.tma_store_wait(0, False)
                            T.sync_threads(0, threads)
                            if T.get_thread_binding(0) == 0:
                                T.fence_sys()
                                T.multimem_signal_add(mcast_signal[event], 1)
                        else:
                            if T.get_thread_binding(0) == 0:
                                T.wait_ge(local_signal[event], signal_target, scope=T.WaitScope.SYS,
                                          semantics=T.WaitSemantics.ACQUIRE)
                            T.sync_threads(0, threads)
                            T.atomic_add(C[
                                local_row * block_M : (local_row + 1) * block_M,
                                column * block_N : (column + 1) * block_N], out,
                                use_tma=True, tma_wait=True, tma_wait_complete=True, dst_pe=owner)
                            T.sync_threads(0, threads)
    if cumulative_signals:
        return main
    return main.specialize({main.params[-1]: 1})
