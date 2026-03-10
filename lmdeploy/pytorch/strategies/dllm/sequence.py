# Copyright (c) OpenMMLab. All rights reserved.
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from torch import Tensor

from lmdeploy.pytorch import consts
from lmdeploy.pytorch.disagg.conn.protocol import MigrationRequest
from lmdeploy.pytorch.engine.model_agent import BatchedOutputs
from lmdeploy.pytorch.messages import (HistoryTokenIds, InputEmbeddings, MessageStatus, MultiModalInputs, SamplingParam,
                                       SchedulerSession, UpdateTokenMode, _to_ndarray)
from lmdeploy.pytorch.model_inputs import ModelInputs, ModelInputsDelta

from ..ar.sequence import SchedulerSequenceDefault
from ..base.sequence import SequenceStrategy

SeqList = List['SchedulerSequenceDLLM']

DLLM_MASKED = consts.DLLM_MASKED
DLLM_UNMASKED = consts.DLLM_UNMASKED
DLLM_CACHED = consts.DLLM_CACHED
DLLM_MASK_DTYPE = np.uint8
DLLM_ORDER_DTYPE = np.int32
DLLM_Entropy_DTYPE = np.float16


class HistoryDLLMMask(HistoryTokenIds):

    def __init__(self, token_ids: np.ndarray = None, dtype: np.dtype = DLLM_MASK_DTYPE):
        super().__init__(token_ids=token_ids, dtype=dtype)


class HistoryDLLMDecodingOrder(HistoryTokenIds):

    def __init__(self, token_ids: np.ndarray = None, dtype: np.dtype = DLLM_ORDER_DTYPE):
        super().__init__(token_ids=token_ids, dtype=dtype)


class HistoryDLLMEntropy(HistoryTokenIds):

    def __init__(self, token_ids: np.ndarray = None, dtype: np.dtype = DLLM_Entropy_DTYPE):
        super().__init__(token_ids=token_ids, dtype=dtype)


@dataclass
class SchedulerSequenceDLLM(SchedulerSequenceDefault):

    # For dllm
    history_dllm_mask: HistoryDLLMMask = field(default_factory=HistoryDLLMMask)
    history_decoding_order: HistoryDLLMDecodingOrder = field(default_factory=HistoryDLLMDecodingOrder)
    history_sampling_entropy: HistoryDLLMEntropy = field(default_factory=HistoryDLLMEntropy)

    def __post_init__(self):
        """Post init."""
        super().__post_init__()
        self._num_valid_ids: int = len(self.history_cache)
        self._strategy: DLLMSequenceStrategy = self._seq_meta.strategy

    @property
    def dllm_mask(self):
        start = self.num_history_ids
        end = start + self._num_token_ids
        return self.history_dllm_mask[start:end]

    @property
    def num_valid_ids(self):
        return self._num_valid_ids

    @property
    def generated_ids(self) -> np.ndarray:
        end = self.num_valid_ids
        start = end - self.num_new_tokens
        return self.history_cache[start:end]
    
    @property
    def generated_decoding_order(self) -> np.ndarray:
        end = self.num_valid_ids
        start = end - self.num_new_tokens
        return self.history_decoding_order._token_ids[start:end]
    
    @property
    def generated_sampling_entropy(self) -> np.ndarray:
        end = self.num_valid_ids
        start = end - self.num_new_tokens
        return self.history_sampling_entropy._token_ids[start:end]

    @property
    def all_dllm_mask(self):
        return self.history_dllm_mask[:self.num_all_ids]

    @property
    def dllm_block_length(self):
        return self._strategy.block_size

    @property
    def dllm_mask_token(self):
        return self._strategy.dllm_mask_token

    def set_stop_pos(self, pos: int):
        dllm_block_length = self.dllm_block_length
        val = dllm_block_length - pos - 1
        self._num_valid_ids -= val
        self.num_new_tokens -= val

    def _update_token_ids_inputs(self,
                                token_ids: np.ndarray,
                                dllm_mask: np.ndarray,
                                decoding_order: np.ndarray,
                                sampling_entropy: np.ndarray):
        """Append tokens."""
        num_tokens = len(token_ids)
        dllm_block_length = self.dllm_block_length
        dllm_mask_token = self.dllm_mask_token
        new_token_ids = [token_ids]
        new_dllm_mask = [dllm_mask]
        new_decoding_order = [decoding_order]
        new_sampling_entropy = [sampling_entropy]

        # add uncached tokens in token_ids
        # for example, [cccc cccc uumm], the [uu] in last block is remain valid.
        num_remain_valid = self.num_valid_ids - self.num_history_ids
        if num_remain_valid != 0:
            prev_token_ids = self.valid_ids[-num_remain_valid:]
            prev_dllm_mask = np.full_like(prev_token_ids, DLLM_UNMASKED, dtype=DLLM_MASK_DTYPE)

            # 对于“回填进来的 remain_valid”，它们不是本次 decode 新产生的，
            # decoding_order / entropy 按 0 处理
            prev_decoding_order = np.zeros_like(prev_token_ids, dtype=DLLM_ORDER_DTYPE)
            prev_sampling_entropy = np.zeros_like(prev_token_ids, dtype=DLLM_Entropy_DTYPE)

            new_token_ids = [prev_token_ids] + new_token_ids
            new_dllm_mask = [prev_dllm_mask] + new_dllm_mask
            new_decoding_order = [prev_decoding_order] + new_decoding_order
            new_sampling_entropy = [prev_sampling_entropy] + new_sampling_entropy

            self.history_cache.resize(self.num_history_ids)
            self.history_dllm_mask.resize(self.num_history_ids)
            self.history_decoding_order.resize(self.num_history_ids)
            self.history_sampling_entropy.resize(self.num_history_ids)

            num_tokens += num_remain_valid

        # pad to align with dllm_block_length
        num_pad = (-num_tokens) % dllm_block_length
        if num_pad > 0:
            pad_ids = np.full_like(token_ids, dllm_mask_token, shape=(num_pad,))
            pad_mask = np.full_like(dllm_mask, DLLM_MASKED, shape=(num_pad,))
            pad_order = np.zeros((num_pad,), dtype=DLLM_ORDER_DTYPE)
            pad_entropy = np.zeros((num_pad,), dtype=DLLM_Entropy_DTYPE)

            new_token_ids += [pad_ids]
            new_dllm_mask += [pad_mask]
            new_decoding_order += [pad_order]
            new_sampling_entropy += [pad_entropy]

        token_ids = np.concatenate(new_token_ids)
        dllm_mask = np.concatenate(new_dllm_mask)
        decoding_order = np.concatenate(new_decoding_order)
        sampling_entropy = np.concatenate(new_sampling_entropy)

        assert len(token_ids) % dllm_block_length == 0

        self.history_cache.append(token_ids)
        self.history_dllm_mask.append(dllm_mask)
        self.history_decoding_order.append(decoding_order)
        self.history_sampling_entropy.append(sampling_entropy)

        self.output_start_pos = self._num_valid_ids + len(token_ids)
        self._num_valid_ids = self.num_history_ids + num_tokens
        self._num_token_ids = len(token_ids)
        self.num_new_tokens = 0

    def _update_token_ids_decode(self,
                                token_ids: np.ndarray,
                                dllm_mask: np.ndarray,
                                decoding_order: np.ndarray,
                                sampling_entropy: np.ndarray):
        """Update token ids for decode.

        Feature:
          - history_decoding_order:
              * non-decoding part stays 0
              * masked tokens: each forward step +1
              * decoded_now (MASKED->UNMASKED): +1 then freeze
              * already decoded: freeze (no longer increases)
          - history_sampling_entropy:
              * only record action entropy at decoded_now step
              * do NOT overwrite entropy for tokens not decoded_now
        """
        # safer: avoid in-place side effects if token_ids shares memory
        token_ids = token_ids.copy()

        num_tokens = len(token_ids)
        dllm_block_length = self.dllm_block_length
        dllm_mask_token = self.dllm_mask_token
        assert num_tokens % dllm_block_length == 0
        num_history_ids = self.num_history_ids

        # --- snapshot old state (before overwrite) ---
        old_mask = self.history_dllm_mask[num_history_ids:].copy()
        old_order = self.history_decoding_order[num_history_ids:].copy()
        old_entropy = self.history_sampling_entropy[num_history_ids:].copy()

        # Fill masked token_ids with mask_token for cache correctness
        token_ids[dllm_mask == DLLM_MASKED] = dllm_mask_token

        # Write token_ids + mask for this step
        self.history_cache[num_history_ids:] = token_ids
        self.history_dllm_mask[num_history_ids:] = dllm_mask

        # --- Update decoding_order ---
        still_masked = (dllm_mask == DLLM_MASKED)
        decoded_now = (old_mask == DLLM_MASKED) & (dllm_mask == DLLM_UNMASKED)
        already_decoded = (old_mask == DLLM_UNMASKED) & (dllm_mask == DLLM_UNMASKED)

        new_order = old_order.copy()
        # masked tokens: each step +1
        new_order[still_masked] = old_order[still_masked] + 1
        # decoded this step: this step counts as +1 then freeze
        new_order[decoded_now] = old_order[decoded_now] + 1
        # already decoded: keep frozen
        new_order[already_decoded] = old_order[already_decoded]

        self.history_decoding_order[num_history_ids:] = new_order

        # --- Update sampling_entropy (action entropy only at decoded_now) ---
        new_entropy = old_entropy.copy()
        if sampling_entropy is not None:
            new_entropy[decoded_now] = sampling_entropy[decoded_now].astype(DLLM_Entropy_DTYPE, copy=False)
        self.history_sampling_entropy[num_history_ids:] = new_entropy

        # check if all blocks are cached
        last_mask = dllm_mask[-dllm_block_length:]
        is_unmasked = np.all(last_mask == DLLM_UNMASKED)
        is_cached = np.all(last_mask == DLLM_CACHED)

        if is_unmasked:
            num_new = dllm_block_length - self._num_valid_ids % dllm_block_length
            self._num_valid_ids += num_new
            self.num_new_tokens += num_new

        if is_cached:
            # add new block
            new_token_ids = np.full_like(token_ids, dllm_mask_token, shape=(dllm_block_length,))
            new_dllm_mask = np.full_like(dllm_mask, DLLM_MASKED, shape=(dllm_block_length,))
            new_order = np.zeros((dllm_block_length,), dtype=DLLM_ORDER_DTYPE)
            new_entropy = np.zeros((dllm_block_length,), dtype=DLLM_Entropy_DTYPE)

            self.history_cache.append(new_token_ids)
            self.history_dllm_mask.append(new_dllm_mask)
            self.history_decoding_order.append(new_order)
            self.history_sampling_entropy.append(new_entropy)

            self._num_history_ids += self._num_token_ids
            self._num_token_ids = dllm_block_length

    def _update_token_ids_prefill(self,
                                 token_ids: np.ndarray,
                                 dllm_mask: np.ndarray,
                                 decoding_order: np.ndarray,
                                 sampling_entropy: np.ndarray):
        """Update token ids for prefill.

        Fix:
          - keep cached region's order/entropy at 0
          - then run the same decode update for the active diffusion block
        """
        dllm_block_length = self.dllm_block_length
        num_history_ids = self.num_history_ids

        # fill input cache
        if self.num_token_ids > dllm_block_length:
            end = self.num_token_ids - dllm_block_length
            self.history_dllm_mask[num_history_ids:end] = DLLM_CACHED
            self.history_decoding_order[num_history_ids:end] = 0
            self.history_sampling_entropy[num_history_ids:end] = 0
            self._num_history_ids += end
            self._num_token_ids -= end

        # decoding update (diffusion block)
        self._update_token_ids_decode(token_ids=token_ids,
                                      dllm_mask=dllm_mask,
                                      decoding_order=decoding_order,
                                      sampling_entropy=sampling_entropy)

    def update_token_ids(self,
                         token_ids: Tensor,
                         multimodals: MultiModalInputs = None,
                         embeddings: List[InputEmbeddings] = None,
                         model_meta: Dict[str, Any] = None,
                         dllm_mask: Tensor = None,
                         sampling_entropy: Tensor = None,
                         mode: UpdateTokenMode = UpdateTokenMode.INPUTS,
                         **kwargs):
        """Update token ids, old token ids will be added to history."""
        # update history image nums
        self._update_embeddings(embeddings)

        # update multimodals
        self._update_multimodals(multimodals)

        self.arrive_time = time.perf_counter()

        token_ids: np.ndarray = _to_ndarray(token_ids)
        if dllm_mask is None:
            dllm_mask = np.full_like(token_ids, DLLM_UNMASKED, dtype=DLLM_MASK_DTYPE)
        dllm_mask: np.ndarray = _to_ndarray(dllm_mask)

        # order is maintained by stateful accumulation during decode;
        # for non-decoding / initialization, it stays 0.
        decoding_order = np.zeros_like(token_ids, dtype=DLLM_ORDER_DTYPE)

        if sampling_entropy is None:
            sampling_entropy = np.zeros_like(token_ids, dtype=DLLM_Entropy_DTYPE)
        sampling_entropy = _to_ndarray(sampling_entropy).astype(DLLM_Entropy_DTYPE, copy=False)

        if mode == UpdateTokenMode.INPUTS:
            self._update_token_ids_inputs(token_ids, dllm_mask,
                                          decoding_order=decoding_order,
                                          sampling_entropy=sampling_entropy)
        elif mode == UpdateTokenMode.PREFILL:
            self._update_token_ids_prefill(token_ids, dllm_mask,
                                           decoding_order=decoding_order,
                                           sampling_entropy=sampling_entropy)
        else:
            self._update_token_ids_decode(token_ids, dllm_mask,
                                          decoding_order=decoding_order,
                                          sampling_entropy=sampling_entropy)

        if model_meta is not None:
            self.model_meta = model_meta

    def set_step(self, step: int):
        """Set step."""
        # reset dllm mask
        start = min(step, self.num_history_ids)
        end = self.num_history_ids
        if end > start:
            self.history_dllm_mask[start:end] = DLLM_MASKED
            self.history_decoding_order[start:end] = 0
            self.history_sampling_entropy[start:end] = 0
        super().set_step(step)


class DLLMSequenceStrategy(SequenceStrategy):

    def __init__(self, block_size: int, dllm_mask_token: int) -> None:
        self.block_size = block_size
        self.dllm_mask_token = dllm_mask_token

    def make_sequence(self,
                      seq_id: int,
                      session: 'SchedulerSession',
                      sampling_param: 'SamplingParam' = None,
                      adapter_name: str = None,
                      migration_request: Optional[MigrationRequest] = None,
                      resp_cache: bool = False,
                      preserve_cache: bool = False) -> 'SchedulerSequenceDLLM':
        """Make sequence."""
        return SchedulerSequenceDLLM(seq_id=seq_id,
                                     session=session,
                                     sampling_param=sampling_param,
                                     adapter_name=adapter_name,
                                     migration_request=migration_request,
                                     resp_cache=resp_cache,
                                     preserve_cache=preserve_cache)

    def update_running(self, running: SeqList, batched_outputs: BatchedOutputs, model_inputs: 'ModelInputs',
                       delta: 'ModelInputsDelta', **kwargs) -> None:
        """Update running sequences."""
        next_token_ids = batched_outputs.next_token_ids
        stopped = batched_outputs.stopped
        stopped = stopped.tolist()
        model_metas = batched_outputs.model_metas
        if model_metas is None:
            model_metas = [None] * len(running)
        dllm_mask = batched_outputs.extra_outputs.dllm_mask
        sampling_entropy = batched_outputs.entropy
        stop_pos = batched_outputs.stop_pos

        if model_inputs is None:
            is_decoding = delta.is_decoding
        else:
            is_decoding = model_inputs.is_decoding

        batch_size = len(running)
        next_token_ids = next_token_ids.view(batch_size, -1).numpy()
        dllm_mask = dllm_mask.view(batch_size, -1).numpy()
        if sampling_entropy is not None:
            sampling_entropy = sampling_entropy.view(batch_size, -1).to(torch.float32).numpy()
        else:
            sampling_entropy = sampling_entropy = np.zeros_like(dllm_mask, dtype=np.float32)
        stop_pos = stop_pos.tolist()
        update_mode = UpdateTokenMode.DECODE if is_decoding else UpdateTokenMode.PREFILL
        for idx, token in enumerate(next_token_ids):
            msg = running[idx]
            stop = stopped[idx]
            model_meta = model_metas[idx]
            mask = dllm_mask[idx]
            entropy = sampling_entropy[idx]
            
            if msg.status != MessageStatus.RUNNING:
                continue

            # fill token
            # NOTE: sampling_entropy is passed via batched_outputs? (not shown in your snippet)
            # If you already have it in batched_outputs, pass it here; otherwise keep current signature usage.
            msg.update_token_ids(token, dllm_mask=mask, sampling_entropy=entropy, model_meta=model_meta, mode=update_mode)
            if stop:
                msg.set_stop_pos(stop_pos[idx])
                msg.state.finish()
