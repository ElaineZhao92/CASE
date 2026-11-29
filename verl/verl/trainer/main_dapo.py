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
"""DAPO entry point: `main_ppo` wired to :class:`RayDAPOTrainer`.

Identical to ``verl.trainer.main_ppo`` (same config, same workers, same CLI) except
that the trainer is the one with DAPO's dynamic sampling. Everything else DAPO needs
is plain config -- see verl/trainer/ppo/dapo_ray_trainer.py and, for the values this
experiment uses, scripts/verl/run_grpo.sh (ALGO=dapo).

    python -m verl.trainer.main_dapo algorithm.filter_groups.enable=True ...
"""

import hydra
import ray

from verl.experimental.reward_loop import migrate_legacy_reward_impl
from verl.trainer.main_ppo import TaskRunner, run_ppo
from verl.utils.device import auto_set_device


class DAPOTaskRunner(TaskRunner):
    """TaskRunner that builds a RayDAPOTrainer instead of a RayPPOTrainer.

    ``TaskRunner.run`` instantiates the module-level ``RayPPOTrainer`` of
    ``verl.trainer.main_ppo``; rebinding that name here -- inside the Ray actor, which
    imports the module fresh in its own process -- swaps the trainer without having to
    duplicate the ~80 lines of worker/dataset setup in ``run``.
    """

    def run(self, config):
        from verl.trainer import main_ppo as main_ppo_module
        from verl.trainer.ppo.dapo_ray_trainer import RayDAPOTrainer

        main_ppo_module.RayPPOTrainer = RayDAPOTrainer
        return super().run(config)


@hydra.main(config_path="config", config_name="ppo_trainer", version_base=None)
def main(config):
    auto_set_device(config)
    config = migrate_legacy_reward_impl(config)
    run_ppo(config, task_runner_class=ray.remote(num_cpus=1)(DAPOTaskRunner))


if __name__ == "__main__":
    main()
