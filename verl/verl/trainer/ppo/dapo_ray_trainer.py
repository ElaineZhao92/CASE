# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright 2025 OPD experiment
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""DAPO trainer: RayPPOTrainer + dynamic sampling.

DAPO (https://github.com/BytedTsinghua-SIA/DAPO) is GRPO plus four changes:

  1. clip-higher                 -> actor.clip_ratio_low / clip_ratio_high  (config)
  2. dynamic sampling            -> THIS FILE
  3. token-level PG loss         -> actor.loss_agg_mode=token-mean          (config)
  4. overlong reward shaping     -> reward_manager=dapo + overlong_buffer   (config)
     (plus: no KL loss / no KL in reward, entropy_coeff=0)

Only (2) needs trainer surgery: after a generation batch has been scored, prompt
groups whose rollouts all got the same reward carry no gradient signal, so they are
dropped and more prompts are generated until ``data.train_batch_size`` prompts with
signal have been collected. Everything else is set on the command line by
``scripts/verl/run_grpo.sh`` when ``ALGO=dapo``.

``fit()`` below is a copy of ``RayPPOTrainer.fit()`` with the dynamic-sampling
accumulator spliced in (search "DAPO dynamic sampling"), which is also how the
upstream recipe does it. When verl is updated, diff this ``fit`` against
``ray_trainer.fit`` and re-apply these five edits:
  * accumulator state initialised just before the epoch loop;
  * ``num_gen_batches += 1`` at the top of each dataloader iteration;
  * the generation batch is called ``new_batch`` until the filter block decides
    how much of it joins ``batch``;
  * token_level_scores / reward extra infos are attached before filtering, and
    the batch-balancing + global_token_num block runs after it (it reorders rows,
    so it has to see the final batch);
  * the accumulator is reset at the end of a completed training step.

Config (all under ``algorithm.filter_groups``, off by default => plain GRPO):
    enable              bool  turn dynamic sampling on
    metric              str   per-trajectory score used to detect degenerate groups:
                              a reward-extra-info key ("acc", DAPO's own choice) or
                              "seq_reward" / "seq_final_reward" (sum of token scores)
    max_num_gen_batches int   generation batches spent on one training batch; <=0 = unlimited

Logged metrics: ``dapo/*`` describe the generation side (prompts generated vs kept,
generation batches per step); every other batch metric (critic/score, response length,
...) is computed on the FILTERED training batch, so it excludes the all-correct and
all-wrong groups -- do not read critic/score/mean as the rollout pass rate.
"""

import uuid
from collections import defaultdict
from pprint import pprint

import numpy as np
import torch
from tqdm import tqdm

from verl import DataProto
from verl.trainer.ppo.core_algos import AdvantageEstimator, agg_loss
from verl.trainer.ppo.metric_utils import (
    compute_data_metrics,
    compute_throughout_metrics,
    compute_timing_metrics,
    compute_variance_proxy_metrics,
)
from verl.trainer.ppo.ray_trainer import (
    RayPPOTrainer,
    apply_kl_penalty,
    compute_advantage,
    compute_response_mask,
    compute_spec_decode_metrics,
)
from verl.trainer.ppo.reward import extract_reward
from verl.trainer.ppo.utils import Role
from verl.utils.checkpoint.checkpoint_manager import should_save_ckpt_esi
from verl.utils.debug import marked_timer
from verl.utils.metric import reduce_metrics
from verl.utils.skip.skip_manager import SkipManager

__all__ = ["RayDAPOTrainer"]

# Consecutive restarts (see the ``usable == 0`` branch in ``fit``) tolerated before the
# run is aborted. A restart means a whole generation budget produced not one trainable
# mini-batch, which in practice means the rollouts are degenerate rather than merely
# unlucky; without a cap the loop retries forever and burns GPUs in silence.
_DAPO_MAX_RESTARTS = 3


class RayDAPOTrainer(RayPPOTrainer):
    """PPO/GRPO trainer with DAPO's dynamic sampling (group filtering + oversampling)."""

    _dapo_metric_warned = False

    def _dapo_filter_config(self) -> tuple[bool, str, int]:
        """Read ``algorithm.filter_groups`` -> (enable, metric, max_num_gen_batches)."""
        cfg = self.config.algorithm.get("filter_groups", None)
        if cfg is None:
            return False, "seq_reward", 0
        enable = bool(cfg.get("enable", False))
        metric = cfg.get("metric", None) or "seq_reward"
        max_num_gen_batches = int(cfg.get("max_num_gen_batches", 0) or 0)
        if enable:
            print(
                f"[dapo] dynamic sampling ON (metric={metric}, "
                f"max_num_gen_batches={max_num_gen_batches or 'unlimited'})",
                flush=True,
            )
        return enable, metric, max_num_gen_batches

    def _dapo_wake_rollout(self) -> None:
        """Wake the rollout replicas AND re-sync their weights before generating again.

        ``fit()`` puts the rollout engine to sleep right after every generation, and in
        this version of verl the only wake-up on the normal path is ``update_weights()``
        at the end of a training step (see the "replace with wake_up method once
        supported" comment in ``ray_trainer._validate``). Dynamic sampling generates
        again WITHOUT a training step in between, so the engine has to be woken here --
        otherwise the next ``generate_sequences`` blocks forever on a sleeping engine and
        the whole job sits idle at ~2GB per GPU with no further log output.

        Waking is NOT enough on its own. A HYBRID replica (rollout fused with the FSDP
        actor -- what every run of this experiment uses) sleeps at level 2, see
        ``vllm_async_server._sleep_hybrid``: level 2 FREES the weight memory and does not
        preserve its content. ``wake_up(tags=["kv_cache", "weights"])`` only re-allocates
        those buffers, so the engine comes back holding garbage; only a full weight sync
        puts the real weights back. Without it every generation batch after the first
        emitted gibberish that scored 0, no prompt group ever had reward variance, and
        the step could never complete (code_dapo round 1: 12h wall clock, 0 steps).
        """
        wake = getattr(self.checkpoint_manager, "wake_up_replicas", None)
        if wake is not None:
            wake()
        self.checkpoint_manager.update_weights(self.global_steps)

    def _dapo_group_metric(self, new_batch: DataProto, metric_name: str) -> np.ndarray:
        """Per-trajectory scalar whose within-group spread decides "has signal".

        Prefers a reward-extra-info key (``acc``: the raw correctness, unaffected by
        overlong shaping, which is what DAPO filters on). Falls back to the summed
        token-level scores when that key was not produced by the reward manager.
        NOTE: "seq_final_reward" equals "seq_reward" here because the in-reward KL
        penalty (if any) is applied later, to the assembled training batch.
        """
        if metric_name not in ("seq_reward", "seq_final_reward"):
            vals = new_batch.non_tensor_batch.get(metric_name, None)
            if vals is not None:
                return np.asarray(vals, dtype=np.float64)
            if not RayDAPOTrainer._dapo_metric_warned:
                RayDAPOTrainer._dapo_metric_warned = True
                print(
                    f"[dapo] filter metric '{metric_name}' not in reward extra info "
                    f"(have {sorted(new_batch.non_tensor_batch.keys())}); using seq_reward"
                )
        return new_batch.batch["token_level_scores"].sum(dim=-1).detach().cpu().numpy()

    def fit(self):
        """
        The training loop of PPO.
        The driver process only need to call the compute functions of the worker group through RPC
        to construct the PPO dataflow.
        The light-weight advantage computation is done on the driver process.
        """
        if self._dump_executor._shutdown:
            self._init_dump_executor()

        from omegaconf import OmegaConf

        from verl.utils.tracking import Tracking

        logger = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )

        self.global_steps = 0

        # load checkpoint and update weights before doing anything
        self._load_checkpoint()
        self.checkpoint_manager.update_weights(self.global_steps)

        current_epoch = self.global_steps // len(self.train_dataloader)

        SkipManager.init(self.config)

        # perform validation before training
        # currently, we only support validation using the reward_function.
        if self.config.trainer.get("val_before_train", True):
            val_metrics = self._validate()
            assert val_metrics, f"{val_metrics=}"
            pprint(f"Initial validation metrics: {val_metrics}")
            logger.log(data=val_metrics, step=self.global_steps)
            if self.config.trainer.get("val_only", False):
                self._shutdown_dump_executor()
                return

        # add tqdm
        progress_bar = tqdm(total=self.total_training_steps, initial=self.global_steps, desc="Training Progress")

        # we start from step 1
        self.global_steps += 1
        last_val_metrics = None
        self.max_steps_duration = 0

        # ---- DAPO dynamic sampling state ----
        # `batch` accumulates the groups that survived filtering across one or more
        # generation batches; it is consumed (and reset) by each actual training step.
        dapo_enable, dapo_metric, dapo_max_gen_batches = self._dapo_filter_config()
        batch = None
        num_prompt_in_batch = 0
        num_gen_batches = 0
        dapo_gen_prompts = 0
        dapo_kept_prompts = 0
        dapo_restarts = 0

        SkipManager.set_step(self.global_steps)

        prev_step_profile = False
        curr_step_profile = (
            self.global_steps in self.config.global_profiler.steps
            if self.config.global_profiler.steps is not None
            else False
        )
        next_step_profile = False

        for epoch in range(current_epoch, self.config.trainer.total_epochs):
            for batch_dict in self.train_dataloader:
                if hasattr(self.actor_rollout_wg, "async_calls_finalize_fn_exec"):
                    self.actor_rollout_wg.async_calls_finalize_fn_exec(blocking=False)
                metrics = {}
                timing_raw = {}
                num_gen_batches += 1

                with marked_timer("start_profile", timing_raw):
                    self._start_profiling(
                        not prev_step_profile and curr_step_profile
                        if self.config.global_profiler.profile_continuous_steps
                        else curr_step_profile
                    )
                new_batch: DataProto = DataProto.from_single_dict(batch_dict)
                new_batch.meta_info["temperature"] = self.config.actor_rollout_ref.rollout.temperature

                # add uid to the batch
                new_batch.non_tensor_batch["uid"] = np.array(
                    [str(uuid.uuid4()) for _ in range(len(new_batch.batch))], dtype=object
                )

                gen_batch = self._get_gen_batch(new_batch)

                # pass global_steps to trace
                gen_batch.meta_info["global_steps"] = self.global_steps
                rollout_n = self.config.actor_rollout_ref.rollout.n
                gen_batch_output = gen_batch.repeat(repeat_times=rollout_n, interleave=True)

                if self.config.algorithm.adv_estimator == AdvantageEstimator.REMAX:
                    # NOTE: REMAX needs one sampled rollout plus one greedy baseline per prompt.
                    # Keep them in a single agent-loop/vLLM request to avoid sending a second
                    # rollout after replicas have been put to sleep, which can leave async vLLM
                    # engines in an invalid state for multi-turn agent workloads.
                    gen_batch_output.non_tensor_batch["__do_sample__"] = np.ones(len(gen_batch_output), dtype=bool)
                    gen_baseline_batch = gen_batch.slice(0, None)
                    gen_baseline_batch.non_tensor_batch["__do_sample__"] = np.zeros(len(gen_baseline_batch), dtype=bool)
                    combined_gen_batch = DataProto.concat([gen_batch_output, gen_baseline_batch])
                    num_sampled_prompts = len(gen_batch_output)
                else:
                    combined_gen_batch = gen_batch_output
                    num_sampled_prompts = len(gen_batch_output)

                is_last_step = self.global_steps >= self.total_training_steps
                with marked_timer("step", timing_raw):
                    # generate a batch
                    with marked_timer("gen", timing_raw, color="red"):
                        if curr_step_profile:
                            self.llm_server_manager.start_profile()
                        combined_gen_output = self.async_rollout_manager.generate_sequences(combined_gen_batch)
                        self.checkpoint_manager.sleep_replicas()
                        if curr_step_profile:
                            self.llm_server_manager.stop_profile()

                        timing_raw.update(combined_gen_output.meta_info["timing"])
                        combined_gen_output.meta_info.pop("timing", None)

                    gen_batch_output = combined_gen_output.slice(0, num_sampled_prompts)
                    if "__do_sample__" in gen_batch_output.non_tensor_batch:
                        gen_batch_output.pop(non_tensor_batch_keys=["__do_sample__"])

                    if self.config.algorithm.adv_estimator == AdvantageEstimator.REMAX:
                        gen_baseline_output = combined_gen_output.slice(num_sampled_prompts, None)
                        if "__do_sample__" in gen_baseline_output.non_tensor_batch:
                            gen_baseline_output.pop(non_tensor_batch_keys=["__do_sample__"])

                        if self.use_rm and "rm_scores" not in gen_baseline_output.batch.keys():
                            baseline_reward = self._compute_reward_colocate(gen_baseline_output)
                            gen_baseline_output = gen_baseline_output.union(baseline_reward)

                        reward_baseline_tensor = gen_baseline_output.batch["rm_scores"].sum(dim=-1)
                        new_batch.batch["reward_baselines"] = reward_baseline_tensor

                        del gen_baseline_output
                    del combined_gen_batch, combined_gen_output
                    # repeat to align with repeated responses in rollout
                    new_batch = new_batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.n, interleave=True)
                    new_batch = new_batch.union(gen_batch_output)

                    if "response_mask" not in new_batch.batch.keys():
                        new_batch.batch["response_mask"] = compute_response_mask(new_batch)
                    with marked_timer("reward", timing_raw, color="yellow"):
                        # compute reward model score
                        if self.use_rm and "rm_scores" not in new_batch.batch.keys():
                            batch_reward = self._compute_reward_colocate(new_batch)
                            new_batch = new_batch.union(batch_reward)

                        # extract reward_tensor and reward_extra_infos_dict for training
                        reward_tensor, reward_extra_infos_dict = extract_reward(new_batch)

                    # ---------------- DAPO dynamic sampling ----------------
                    # Scores (and reward extra infos, e.g. "acc") are attached to the
                    # generation batch here, BEFORE filtering, so surviving groups carry
                    # them through the concatenation below.
                    new_batch.batch["token_level_scores"] = reward_tensor
                    if reward_extra_infos_dict:
                        new_batch.non_tensor_batch.update(
                            {k: np.array(v) for k, v in reward_extra_infos_dict.items()}
                        )

                    if not dapo_enable:
                        batch = new_batch
                    else:
                        rollout_n = self.config.actor_rollout_ref.rollout.n
                        uids = new_batch.non_tensor_batch["uid"]
                        vals = self._dapo_group_metric(new_batch, dapo_metric)
                        uid2vals = defaultdict(list)
                        for uid, val in zip(uids, vals):
                            uid2vals[uid].append(val)
                        # a group whose rollouts all score the same gives zero advantage to
                        # every one of its trajectories -> no gradient signal, drop it.
                        kept_uids = {u for u, v in uid2vals.items() if len(v) == 1 or np.std(v) > 0}
                        dapo_gen_prompts += len(uid2vals)
                        dapo_kept_prompts += len(kept_uids)
                        if kept_uids:
                            keep_idx = [i for i, u in enumerate(uids) if u in kept_uids]
                            new_batch = new_batch[keep_idx]
                            num_prompt_in_batch += len(kept_uids)
                            batch = new_batch if batch is None else DataProto.concat([batch, new_batch])

                        prompt_bsz = self.config.data.train_batch_size
                        if num_prompt_in_batch < prompt_bsz:
                            if dapo_max_gen_batches <= 0 or num_gen_batches < dapo_max_gen_batches:
                                print(
                                    f"[dapo] step {self.global_steps}: {num_prompt_in_batch}/{prompt_bsz} "
                                    f"prompts with signal after {num_gen_batches} generation batch(es) "
                                    f"-> generating more",
                                    flush=True,
                                )
                                self._dapo_wake_rollout()
                                continue
                            # Generation budget exhausted. Upstream DAPO raises here; a round
                            # of this experiment is worth more than exactness, so train on what
                            # survived instead, truncated to a whole number of mini-batches
                            # (verl requires len(batch) % (ppo_mini_batch_size * rollout.n) == 0).
                            mini_bsz = self.config.actor_rollout_ref.actor.ppo_mini_batch_size
                            usable = (num_prompt_in_batch // mini_bsz) * mini_bsz
                            if usable == 0:
                                dapo_restarts += 1
                                if dapo_restarts > _DAPO_MAX_RESTARTS:
                                    raise RuntimeError(
                                        f"[dapo] step {self.global_steps}: {dapo_restarts} consecutive "
                                        f"restarts, each spending {dapo_max_gen_batches} generation "
                                        f"batches without collecting one trainable mini-batch "
                                        f"(ppo_mini_batch_size={mini_bsz}). The rollouts are degenerate "
                                        f"(every group scores the same), not merely unlucky -- aborting "
                                        f"instead of retrying forever."
                                    )
                                print(
                                    f"[dapo] step {self.global_steps}: only {num_prompt_in_batch} prompts "
                                    f"with signal after {num_gen_batches} generation batch(es) "
                                    f"(< ppo_mini_batch_size={mini_bsz}) -> dropping them and restarting "
                                    f"({dapo_restarts}/{_DAPO_MAX_RESTARTS})",
                                    flush=True,
                                )
                                batch, num_prompt_in_batch, num_gen_batches = None, 0, 0
                                dapo_gen_prompts = dapo_kept_prompts = 0
                                self._dapo_wake_rollout()
                                continue
                            print(
                                f"[dapo] step {self.global_steps}: generation budget "
                                f"({dapo_max_gen_batches} batches) exhausted with "
                                f"{num_prompt_in_batch}/{prompt_bsz} prompts -> training on {usable}"
                            )
                            batch = batch[: usable * rollout_n]
                        else:
                            batch = batch[: prompt_bsz * rollout_n]
                        metrics["dapo/num_gen_batches"] = num_gen_batches
                        metrics["dapo/prompts_generated"] = dapo_gen_prompts
                        metrics["dapo/prompts_kept"] = dapo_kept_prompts
                        metrics["dapo/keep_ratio"] = dapo_kept_prompts / max(dapo_gen_prompts, 1)
                        metrics["dapo/prompts_trained"] = len(batch) // rollout_n
                    # after the (possible) concatenation the extra infos live on `batch`
                    reward_extra_infos_dict = {
                        k: batch.non_tensor_batch[k]
                        for k in reward_extra_infos_dict
                        if k in batch.non_tensor_batch
                    }

                    # Balance the number of valid tokens across DP ranks.
                    # NOTE: This usually changes the order of data in the `batch`,
                    # which won't affect the advantage calculation (since it's based on uid),
                    # but might affect the loss calculation (due to the change of mini-batching).
                    if self.config.trainer.balance_batch:
                        self._balance_batch(batch, metrics=metrics)

                    # compute global_valid tokens
                    batch.meta_info["global_token_num"] = torch.sum(batch.batch["attention_mask"], dim=-1).tolist()
                    # get images_seqlens
                    images_seqlens_all = []
                    for multi_modal_input in batch.non_tensor_batch["multi_modal_inputs"]:
                        if "image_grid_thw" not in multi_modal_input.keys():
                            continue
                        images_seqlens_all.extend(multi_modal_input["images_seqlens"].tolist())
                    batch.meta_info["images_seqlens"] = images_seqlens_all

                    # Operating Mode Selection:
                    # - Bypass mode: Sets old_log_probs = rollout_log_probs (2 policies: π_rollout, π_θ)
                    # - Decoupled mode: Recomputes old_log_probs as proximal anchor (3 policies: π_rollout, π_old, π_θ)
                    #   Note: π_old computed once per data batch, serves as stable reference during mini-batch updates
                    rollout_corr_config = self.config.algorithm.get("rollout_correction", None)
                    bypass_recomputing_logprobs = rollout_corr_config and rollout_corr_config.get("bypass_mode", False)
                    if bypass_recomputing_logprobs:  # Use `rollout_log_probs`
                        from verl.trainer.ppo.rollout_corr_helper import apply_bypass_mode

                        apply_bypass_mode(
                            batch=batch,
                            rollout_corr_config=rollout_corr_config,
                            policy_loss_config=self.config.actor_rollout_ref.actor.policy_loss,
                        )
                    else:  # Recompute old_log_probs
                        with marked_timer("old_log_prob", timing_raw, color="blue"):
                            old_log_prob, old_log_prob_mfu = self._compute_old_log_prob(batch)
                            entropys = old_log_prob.batch["entropys"]
                            response_masks = batch.batch["response_mask"]
                            actor_config = self.config.actor_rollout_ref.actor
                            entropy_agg = agg_loss(
                                loss_mat=entropys,
                                loss_mask=response_masks,
                                loss_agg_mode=actor_config.loss_agg_mode,
                                loss_scale_factor=actor_config.loss_scale_factor,
                            )
                            old_log_prob_metrics = {
                                "actor/entropy": entropy_agg.detach().item(),
                                "perf/mfu/actor_infer": old_log_prob_mfu,
                            }
                            metrics.update(old_log_prob_metrics)
                            old_log_prob.batch.pop("entropys")
                            if "routed_experts" in batch.batch and "routed_experts" in old_log_prob.batch:
                                raise ValueError(
                                    "Detected conflicting router replay configuration: "
                                    "router_replay.mode='R2' and enable_rollout_routing_replay=True "
                                    "cannot be enabled simultaneously. "
                                    "The enable_rollout_routing_replay option is only used in R3 mode; "
                                    "it should not be set when using R2 mode."
                                )
                            batch = batch.union(old_log_prob)
                            if "rollout_log_probs" in batch.batch.keys():
                                # TODO: we may want to add diff of probs too.
                                from verl.utils.debug.metrics import calculate_debug_metrics

                                metrics.update(calculate_debug_metrics(batch))

                    assert "old_log_probs" in batch.batch, f'"old_log_prob" not in {batch.batch.keys()=}'

                    if self.use_reference_policy:
                        # compute reference log_prob
                        with marked_timer(str(Role.RefPolicy), timing_raw, color="olive"):
                            ref_log_prob = self._compute_ref_log_prob(batch)
                            batch = batch.union(ref_log_prob)

                    # compute values
                    if self.use_critic:
                        with marked_timer("values", timing_raw, color="cyan"):
                            values = self._compute_values(batch)
                            batch = batch.union(values)

                    with marked_timer("adv", timing_raw, color="brown"):
                        # we combine with rule-based rm
                        # NOTE: token_level_scores and the reward extra infos were attached to
                        # the generation batch(es) above, before dynamic sampling filtered them.

                        # compute rewards. apply_kl_penalty if available
                        if self.config.algorithm.use_kl_in_reward:
                            batch, kl_metrics = apply_kl_penalty(
                                batch, kl_ctrl=self.kl_ctrl_in_reward, kl_penalty=self.config.algorithm.kl_penalty
                            )
                            metrics.update(kl_metrics)
                        else:
                            batch.batch["token_level_rewards"] = batch.batch["token_level_scores"]

                        # Compute rollout correction: IS weights, rejection sampling, and metrics
                        # Only runs in decoupled mode (computes once per batch using stable π_old)
                        # In bypass mode, this is skipped - actor computes metrics from evolving π_θ vs π_rollout
                        if (
                            rollout_corr_config is not None
                            and "rollout_log_probs" in batch.batch
                            and not bypass_recomputing_logprobs  # Only in decoupled mode
                        ):
                            from verl.trainer.ppo.rollout_corr_helper import compute_rollout_correction_and_add_to_batch

                            # Compute IS weights, apply rejection sampling, compute metrics
                            batch, is_metrics = compute_rollout_correction_and_add_to_batch(batch, rollout_corr_config)
                            # IS and off-policy metrics already have rollout_corr/ prefix
                            metrics.update(is_metrics)

                        # compute advantages, executed on the driver process
                        norm_adv_by_std_in_grpo = self.config.algorithm.get(
                            "norm_adv_by_std_in_grpo", True
                        )  # GRPO adv normalization factor

                        batch = compute_advantage(
                            batch,
                            adv_estimator=self.config.algorithm.adv_estimator,
                            gamma=self.config.algorithm.gamma,
                            lam=self.config.algorithm.lam,
                            num_repeat=self.config.actor_rollout_ref.rollout.n,
                            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
                            config=self.config.algorithm,
                        )

                    # update critic
                    if self.use_critic:
                        with marked_timer("update_critic", timing_raw, color="pink"):
                            critic_output = self._update_critic(batch)
                        critic_output_metrics = reduce_metrics(critic_output.meta_info["metrics"])
                        metrics.update(critic_output_metrics)

                    # implement critic warmup
                    if self.config.trainer.critic_warmup > self.global_steps:
                        # Still in critic warmup, only update weights to wake up rollout replicas.
                        self.checkpoint_manager.update_weights(self.global_steps)
                    else:
                        # update actor
                        with marked_timer("update_actor", timing_raw, color="red"):
                            actor_output = self._update_actor(batch)

                        # Check if the ESI (Elastic Server Instance)/training plan is close to expiration.
                        esi_close_to_expiration = should_save_ckpt_esi(
                            max_steps_duration=self.max_steps_duration,
                            redundant_time=self.config.trainer.esi_redundant_time,
                        )
                        # Check if the conditions for saving a checkpoint are met.
                        # The conditions include a mandatory condition (1) and
                        # one of the following optional conditions (2/3/4):
                        # 1. The save frequency is set to a positive value.
                        # 2. It's the last training step.
                        # 3. The current step number is a multiple of the save frequency.
                        # 4. The ESI(Elastic Server Instance)/training plan is close to expiration.
                        if self.config.trainer.save_freq > 0 and (
                            is_last_step
                            or self.global_steps % self.config.trainer.save_freq == 0
                            or esi_close_to_expiration
                        ):
                            if esi_close_to_expiration:
                                print("Force saving checkpoint: ESI instance expiration approaching.")
                            with marked_timer("save_checkpoint", timing_raw, color="green"):
                                self._save_checkpoint()

                        # update weights from trainer to rollout
                        with marked_timer("update_weights", timing_raw, color="red"):
                            self.checkpoint_manager.update_weights(self.global_steps)

                        actor_output_metrics = reduce_metrics(actor_output.meta_info["metrics"])
                        metrics.update(actor_output_metrics)

                    # Log rollout generations if enabled
                    rollout_data_dir = self.config.trainer.get("rollout_data_dir", None)
                    if rollout_data_dir:
                        self._log_rollout_data(batch, reward_extra_infos_dict, timing_raw, rollout_data_dir)

                # validate
                if self.config.trainer.test_freq > 0 and (
                    is_last_step or self.global_steps % self.config.trainer.test_freq == 0
                ):
                    with marked_timer("testing", timing_raw, color="green"):
                        val_metrics: dict = self._validate()
                        if is_last_step:
                            last_val_metrics = val_metrics
                    metrics.update(val_metrics)

                with marked_timer("stop_profile", timing_raw):
                    next_step_profile = (
                        self.global_steps + 1 in self.config.global_profiler.steps
                        if self.config.global_profiler.steps is not None
                        else False
                    )
                    self._stop_profiling(
                        curr_step_profile and not next_step_profile
                        if self.config.global_profiler.profile_continuous_steps
                        else curr_step_profile
                    )
                    prev_step_profile = curr_step_profile
                    curr_step_profile = next_step_profile

                steps_duration = timing_raw["step"]
                self.max_steps_duration = max(self.max_steps_duration, steps_duration)

                # training metrics
                metrics.update(
                    {
                        "training/global_step": self.global_steps,
                        "training/epoch": epoch,
                    }
                )
                # collect metrics
                metrics.update(compute_data_metrics(batch=batch, use_critic=self.use_critic))
                # GDPO per-component reward metrics
                gdpo_reward_keys = self.config.algorithm.get("gdpo_reward_keys", None)
                if gdpo_reward_keys and self.config.algorithm.adv_estimator in ("gdpo", AdvantageEstimator.GDPO):
                    for key in gdpo_reward_keys:
                        if key in batch.non_tensor_batch:
                            vals = np.asarray(batch.non_tensor_batch[key], dtype=np.float32)
                            metrics[f"gdpo/{key}/mean"] = float(np.mean(vals))
                            metrics[f"gdpo/{key}/std"] = float(np.std(vals))
                            metrics[f"gdpo/{key}/max"] = float(np.max(vals))
                            metrics[f"gdpo/{key}/min"] = float(np.min(vals))
                metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))
                # TODO: implement actual tflpo and theoretical tflpo
                n_gpus = self.resource_pool_manager.get_n_gpus()
                metrics.update(compute_throughout_metrics(batch=batch, timing_raw=timing_raw, n_gpus=n_gpus))
                # compute variance proxy metrics
                gradient_norm = metrics.get("actor/grad_norm", None)
                metrics.update(compute_variance_proxy_metrics(batch=batch, gradient_norm=gradient_norm))
                # Note: mismatch metrics (KL, PPL, etc.) are collected at line 1179 after advantage computation

                # Per-request spec decode metrics.
                metrics.update(
                    compute_spec_decode_metrics(
                        batch.non_tensor_batch.get("spec_num_draft_tokens", None),
                        batch.non_tensor_batch.get("spec_num_accepted_tokens", None),
                        batch.non_tensor_batch.get("spec_num_verify_steps", None),
                    )
                )

                # TODO: make a canonical logger that supports various backend
                logger.log(data=metrics, step=self.global_steps)

                progress_bar.update(1)
                self.global_steps += 1
                SkipManager.set_step(self.global_steps)

                if is_last_step:
                    if hasattr(self.actor_rollout_wg, "async_calls_finalize_fn_exec"):
                        self.actor_rollout_wg.async_calls_finalize_fn_exec(blocking=True)
                    self._shutdown_dump_executor()
                    pprint(f"Final validation metrics: {last_val_metrics}")
                    progress_bar.close()
                    return

                # this is experimental and may be changed/removed in the future
                # in favor of a general-purpose data buffer pool
                if hasattr(self.train_dataset, "on_batch_end"):
                    # The dataset may be changed after each training batch
                    self.train_dataset.on_batch_end(batch=batch)

                # this training step consumed the accumulated batch
                batch, num_prompt_in_batch, num_gen_batches = None, 0, 0
                dapo_gen_prompts = dapo_kept_prompts = 0
                dapo_restarts = 0

        # Ensure dump executor is shut down when training loop ends without reaching is_last_step
        self._shutdown_dump_executor()
