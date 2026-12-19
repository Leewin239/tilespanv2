"""A common producer/consumer plan for three distributed linear subgraphs.

AllGather publishes input regions before GEMM. ReduceScatter consumes GEMM
output regions on their row owner. AllReduce consumes partial output regions
on a reduction owner and publishes the replicated result. Scheduling and
buffer reuse may change; collective semantics and visible outputs do not.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class CollectiveExecutionPlan:
    op: str
    rows: int
    columns: int
    reduction: int
    ranks: int
    grid_ctas: int
    comm_ctas: int
    tile_rows: int = 128
    tile_columns: int = 256
    tile_k: int = 64
    stages: int = 4
    row_group: int = 12
    owner_major: bool = False
    row_major: bool = False
    remote_group: int = 1
    epilogue: str = "immediate"
    direct_epilogue: bool = False
    reduction_elements: int = 4096
    contiguous_consumers: bool = False
    signal_cohort: int = 1
    owner_offset: int = 0
    vector_consumer: bool = False
    comm_k_tiles: int = 2
    comm_row_tiles: int = 2
    tma_publish: bool = False
    warp_specialized: bool = False
    cache_policy: str = "normal"
    compute_threads: int = 256
    execution_mode: str = "fused"

    def __post_init__(self):
        if self.op not in ("ag", "rs", "ar"):
            raise ValueError("unknown collective pattern")
        if self.compute_threads not in (128, 256):
            raise ValueError("compute role must use one or two warp groups")
        if self.execution_mode not in ("fused", "collective_then_compute"):
            raise ValueError("unknown collective execution mode")
        if self.execution_mode != "fused" and self.op != "ag":
            raise ValueError("sequential collective lowering currently supports AG")
        if self.cache_policy not in ("normal", "retain_weights", "stream_outputs", "retain_stream"):
            raise ValueError("unknown tile cache lifetime policy")
        if self.cache_policy != "normal" and self.op != "ag":
            raise ValueError("cache hints currently lower only for AG")
        if self.op == "rs" and self.epilogue in ("owner_consume", "owner_initialize"):
            if not self.row_major or self.owner_major or self.signal_cohort != 1:
                raise ValueError("explicit RS publication requires row-major traversal and per-tile events")
        for value in (self.rows, self.columns, self.reduction, self.ranks, self.grid_ctas,
                      self.tile_rows, self.tile_columns, self.tile_k, self.stages,
                      self.row_group, self.remote_group, self.reduction_elements, self.signal_cohort):
            if type(value) is not int or value <= 0:
                raise ValueError("plan dimensions must be positive integers")
        if self.comm_k_tiles not in (1, 2) or self.comm_row_tiles not in (1, 2) or type(self.owner_offset) is not int or not 0 <= self.owner_offset < self.ranks:
            raise ValueError("invalid communication K extent or output-owner offset")
        if self.ranks < 2 or self.rows % (self.tile_rows * self.ranks):
            raise ValueError("row tiles must respect equal rank shards")
        local_k = self.reduction // self.ranks if self.op == "rs" else self.reduction
        local_n = self.columns // self.ranks if self.op == "ag" else self.columns
        if self.op == "rs" and self.reduction % self.ranks:
            raise ValueError("RS reduction dimension must split across ranks")
        if local_k % self.tile_k or local_n % self.tile_columns:
            raise ValueError("GEMM tiles must divide local dimensions")
        if self.op == "ag" and (self.columns % self.ranks or self.rows % (self.comm_row_tiles * self.tile_rows * self.ranks) or local_k % (self.comm_k_tiles * self.tile_k)):
            raise ValueError("AG communication tiles must align with rank shards")
        if self.execution_mode == "collective_then_compute":
            if self.comm_ctas != 0:
                raise ValueError("sequential launch does not reserve communication CTAs")
        elif self.op == "rs" and self.epilogue != "owner_consume":
            if self.comm_ctas != 0:
                raise ValueError("RS uses inline reduction without dedicated communication CTAs")
        elif not 0 < self.comm_ctas < self.grid_ctas:
            raise ValueError("communication must leave at least one compute CTA")
        if (self.op == "ar" or self.epilogue == "owner_consume") and (self.reduction_elements % self.tile_columns or
                                 self.tile_rows * self.tile_columns % self.reduction_elements):
            raise ValueError("AR reduction regions must tile GEMM outputs")
        legal = {"ag": ("immediate", "deferred", "full", "deferred_full"),
                 "rs": ("immediate", "paired", "deferred_pair", "full", "deferred_full", "owner_consume", "owner_initialize"),
                 "ar": ("immediate",)}
        if self.epilogue not in legal[self.op]:
            raise ValueError("unsupported output-buffer lifetime policy")

    @property
    def compute_ctas(self):
        return self.grid_ctas - self.comm_ctas

    @property
    def transfer_phase(self):
        return "before_compute" if self.op == "ag" else "after_compute"

    def output_owner(self, row, column, rank):
        if self.op == "rs":
            return row // (self.rows // self.tile_rows // self.ranks)
        if self.op == "ag":
            return rank
        return None  # Replicated output is consumed on every rank.

    def readiness_event(self, tile_id, rank=0):
        """AR producer cohorts publish only after every covered output store."""
        if self.op == "rs" and self.epilogue == "owner_initialize":
            row, column = self.tiles(rank)[tile_id]
            return row * (self.columns // self.tile_columns) + column
        wave, cta = divmod(tile_id, self.compute_ctas)
        return (wave // self.signal_cohort) * self.compute_ctas + cta

    def reduction_consumer(self, tile_id):
        """Return the unique AR (rank, communication CTA) consuming a tile."""
        if self.op == "rs" and self.epilogue == "owner_consume":
            per_rank = (self.rows // self.tile_rows) * (self.columns // self.tile_columns) // self.ranks
            owner, within = divmod(tile_id, per_rank)
            return owner, within % self.comm_ctas
        if self.op != "ar":
            raise ValueError("reduction-consumer assignment is specific to replicated reductions")
        if self.contiguous_consumers:
            within = tile_id % (self.comm_ctas * self.ranks)
            return divmod(within, self.comm_ctas)
        rank = tile_id % self.ranks
        return rank, (tile_id // self.ranks) % self.comm_ctas

    def tiles(self, rank):
        """Enumerate the same logical traversal that each backend lowers."""
        m = self.rows // self.tile_rows
        n = (self.columns // self.ranks if self.op == "ag" else self.columns) // self.tile_columns

        def grouped(start, rows, group):
            return [(row, col) for base in range(start, start + rows, group)
                    for col in range(n) for row in range(base, min(base + group, start + rows))]

        if self.op == "ag":
            if self.execution_mode == "collective_then_compute":
                return grouped(0, m, self.row_group)
            shard = m // self.ranks
            local = grouped(rank * shard, shard, self.row_group)
            remote = [(peer * shard + row, col)
                      for start in range(0, shard, self.remote_group)
                      for col in range(n)
                      for row in range(start, min(start + self.remote_group, shard))
                      for peer in range(self.ranks) if peer != rank]
            return local + remote
        if self.op == "rs" and self.owner_major:
            return [tile for step in range(self.ranks)
                    for tile in grouped(((rank + step + self.owner_offset) % self.ranks) * (m // self.ranks),
                                        m // self.ranks, self.row_group)]
        if self.row_major:
            if self.op == "rs" and self.epilogue == "owner_initialize":
                shard = m // self.ranks
                return [(owner * shard + row, col) for step in range(self.ranks)
                        for owner in ((rank + step) % self.ranks,)
                        for row in range(shard) for col in range(n)]
            return [(row, col) for row in range(m) for col in range(n)]
        order = grouped(0, m, self.row_group)
        if self.op == "rs":
            offset = ((rank + 1) * (m // self.ranks) * n) % len(order)
            return order[offset:] + order[:offset]
        return order

    def compile(self, *, cumulative_signals=False):
        common = (self.rows, self.columns, self.reduction, self.ranks,
                  self.tile_rows, self.tile_columns, self.tile_k, self.compute_threads,
                  self.row_group, self.stages)
        if self.op == "ag":
            if self.execution_mode == "collective_then_compute":
                from .kernels.planned_gemm import planned_gemm_kernel
                return planned_gemm_kernel(
                    self.rows, self.columns // self.ranks, self.reduction,
                    self.tile_rows, self.tile_columns, self.tile_k, self.compute_threads,
                    self.row_group, self.stages, self.grid_ctas, self.tma_publish)
            from .kernels.ag import ag_gemm_sm_specialized_kernel
            return ag_gemm_sm_specialized_kernel(
                *common, True, grid_ctas=self.grid_ctas,
                remote_group_rows=self.remote_group,
                defer_tma_writeback=self.epilogue in ("deferred", "deferred_full"),
                direct_epilogue=self.direct_epilogue,
                writeback_rows=self.tile_rows if self.epilogue in ("full", "deferred_full") else 0,
                comm_k_tiles=self.comm_k_tiles,
                comm_rows_per_tile=self.comm_row_tiles,
                retain_weights=self.cache_policy in ("retain_weights", "retain_stream"),
                stream_outputs=self.cache_policy in ("stream_outputs", "retain_stream"),
                cumulative_signals=cumulative_signals,
            )
        if self.op == "rs":
            if cumulative_signals and self.epilogue != "owner_initialize":
                raise ValueError("inline reductions do not have a readiness counter")
            if self.epilogue == "owner_initialize":
                from .kernels.rs import gemm_rs_owner_initialize_kernel
                return gemm_rs_owner_initialize_kernel(*common, grid_ctas=self.grid_ctas,
                                                       cumulative_signals=cumulative_signals)
            if self.epilogue == "owner_consume":
                from .kernels.ar import gemm_ar_sm_specialized_kernel
                local = (self.rows, self.columns, self.reduction // self.ranks, self.ranks,
                         self.tile_rows, self.tile_columns, self.tile_k, self.compute_threads, self.row_group, self.stages)
                return gemm_ar_sm_specialized_kernel(
                    *local, self.reduction_elements, grid_ctas=self.grid_ctas,
                    row_major=True, rank_local_output=True, tma_publish=self.tma_publish,
                    local_vector_store=True,
                )
            from .kernels.rs import gemm_rs_specialized_kernel
            return gemm_rs_specialized_kernel(
                *common, True, grid_ctas=self.grid_ctas, owner_major=self.owner_major,
                paired_store=self.epilogue in ("paired", "deferred_pair"),
                single_tile_epilogue=self.epilogue in ("full", "deferred_full"),
                defer_store_wait=self.epilogue in ("deferred_pair", "deferred_full"),
                owner_offset=self.owner_offset,
                warp_specialized=self.warp_specialized,
            )
        from .kernels.ar import gemm_ar_sm_specialized_kernel
        return gemm_ar_sm_specialized_kernel(
            *common, self.reduction_elements, grid_ctas=self.grid_ctas,
            row_major=self.row_major, contiguous_reduction=self.contiguous_consumers,
            signal_cohort=self.signal_cohort,
            vector_consumer=self.vector_consumer,
            tma_publish=self.tma_publish,
            cumulative_signals=cumulative_signals,
        )
