# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License"). You
# may not use this file except in compliance with the License. A copy of
# the License is located at
#
#     http://aws.amazon.com/apache2.0/
#
# or in the "license" file accompanying this file. This file is
# distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF
# ANY KIND, either express or implied. See the License for the specific
# language governing permissions and limitations under the License.
"""Default search spaces, per fine-tuning technique.

Runs inside the sweep's Processing job; not part of the public API.
"""

# Search Space Defaults

# Which hyperparameters the sweep tunes, per technique, and over what range.
#
# Static defaults, not customer-editable. Knobs left out of a table are held at
# the recipe's value on purpose; DELIBERATELY_FIXED names the ones that matter.
#
# Ranges are plain tuples so nothing outside the optimizer adapter needs syne-tune:
#
#     ("log",    lo, hi)   continuous, log-scaled — for values spanning orders of magnitude
#     ("linear", lo, hi)   continuous, uniform
#     ("int",    lo, hi)   integers, INCLUSIVE of hi
#     ("choice", [a, b])   a closed set — for knobs whose recipe declares an enum
#
# Stdlib only; no imports at all.

# The Defaults Table

#: SFT LoRA. Three dimensions (the recommended size); see DELIBERATELY_FIXED for
#: lora_alpha and global_batch_size.
#:
#: max_epochs is searched over 1 to 10. Epochs is
#: compute-aliased, so higher values cost more.
#:
#: Ranges are cut to the recipe's limits at sweep start, so a model whose recipe
#: allows less never gets a value it would refuse.
SFT_LORA = {
    "learning_rate": ("log", 1e-5, 1e-3),
    "lora_rank": ("choice", [8, 16, 32, 64, 128]),
    "max_epochs": ("int", 1, 10),
}

#: DPO. SFT's knobs resolve here because DPO is also a LoRA fine-tune.
#:
#: The learning rate sits lower than SFT's: the DPO loss is built from log-prob
#: ratios, so it is sharper, and DPO usually starts from an SFT model.
#:
#: adam_beta reads like an optimizer setting but is DPO's preference-strength beta
#: (display name "Beta value": "Controls how strongly the model enforces preference
#: rankings"). Searched so a DPO sweep tunes preference behaviour, not only the
#: adapter and schedule.
DPO_LORA = {
    "learning_rate": ("log", 1e-7, 1e-4),
    "lora_rank": ("choice", [8, 16, 32, 64, 128]),
    "max_epochs": ("int", 1, 10),
    "adam_beta": ("log", 1e-3, 1e-1),
}

#: RLVR and RLAIF, from the recipes' override specs (29 settable knobs each).
#: lora_rank uses the same enum as SFT; lora_alpha is held fixed as elsewhere.
#:
#: kl_loss_coef is the one RL-specific knob added: not compute-aliased, recipe range
#: 0 to 0.1 (default 0.001). Floored above zero because 0 disables the KL term.
#:
#: Left out: see RL_DELIBERATELY_FIXED. Note the RL recipes' global_batch_size enum
#: starts at 128 rather than SFT's 8.
RL_CONSERVATIVE = {
    "learning_rate": ("log", 1e-6, 1e-4),
    "lora_rank": ("choice", [8, 16, 32, 64, 128]),
    "kl_loss_coef": ("log", 1e-4, 1e-1),
    "max_epochs": ("int", 1, 10),
}

SEARCH_SPACE_DEFAULTS = {
    "sft": SFT_LORA,
    "dpo": DPO_LORA,
    "rlvr": RL_CONSERVATIVE,
    "rlaif_builtin": RL_CONSERVATIVE,
    "rlaif_custom_prompt": RL_CONSERVATIVE,
}

#: Knobs held fixed on purpose, and why.
DELIBERATELY_FIXED = {
    "global_batch_size": (
        "tied to epochs, so epochs is the knob to vary instead: halving the batch "
        "roughly doubles the effective passes over the data, which means tuning batch "
        "size measures training volume rather than a hyperparameter: a sweep "
        "including it drives it to its minimum and reports a boundary optimum. Left at "
        "the recipe DEFAULT, not pinned small — the only reason to change it is a "
        "memory limit."
    ),
    "lora_alpha": (
        "held at the recipe default rather than searched alongside lora_rank. The two "
        "set adapter capacity together, so searching both spends the budget on a "
        "second dimension that largely restates the first, and three dimensions is the "
        "recommended size for these sweeps."
    ),
}

#: The same, for knobs only the RL recipes declare. Separate because tests require
#: DELIBERATELY_FIXED to name only knobs every technique has.
RL_DELIBERATELY_FIXED = {
    "rollout_n": (
        "the same trap as global_batch_size: more rollouts per prompt is more "
        "generation and more training signal, so a sweep over it would measure "
        "spend rather than configuration — and GRPO's cost scales almost linearly "
        "with it, so the searcher would be choosing the bill. The recipe declares "
        "1 to 32 with a default of 8."
    ),
    "clip_ratio_low": (
        "a GRPO stability control. A real knob (0 to 0.5, default 0.2), left fixed "
        "because its default is usually right and a sweep driving it without expert "
        "input is as likely to destabilise training as to improve it."
    ),
    "clip_ratio_high": ("as clip_ratio_low."),
    "warmup_steps": (
        "schedule shaping rather than a hyperparameter of the model, and partly "
        "compute-aliased through lr_warmup_steps_ratio. verl trials set it to 0, "
        "so warmup follows the ratio and cannot outlast a short trial."
    ),
    "weight_decay": (
        "regularisation whose default of 0.01 is conventional; worth revisiting "
        "with expert input rather than searching blind."
    ),
}

#: Knobs a recipe family does not declare, dropped from its search space. Nova
#: sizes its adapter with lora_alpha alone and has no lora_rank.
NOT_IN_FAMILY = {"nova": ("lora_rank",)}

# Lookup


def for_recipe(space, family):
    """``space`` without the knobs ``family``'s recipes do not declare."""
    return {name: spec for name, spec in space.items() if name not in NOT_IN_FAMILY.get(family, ())}


def for_technique(technique):
    """The default search space for one technique.

    Returns a copy, so a caller cannot mutate the table for the next sweep.
    """
    if technique not in SEARCH_SPACE_DEFAULTS:
        raise ValueError(
            f"no default search space for technique {technique!r}. "
            f"Known: {sorted(SEARCH_SPACE_DEFAULTS)}"
        )
    return dict(SEARCH_SPACE_DEFAULTS[technique])
