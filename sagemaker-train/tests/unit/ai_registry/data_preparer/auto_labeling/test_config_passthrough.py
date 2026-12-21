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
"""Every labeling ``Config`` key reaches the submitted request, or the request is refused.

``CONFIG_KEYS`` lists each object of ``DatasetOptions.Config`` and the keys the labeling
container's config parser and the service's CreateJob validator accept in it. For each
key, a request document that sets it goes through :func:`labeling_options_from_document`
(the path :func:`submit_labeling_job` takes) and comes back unchanged. A key the SDK does
not type, at any depth, is refused by name; it never leaves the request without an error.
"""

from __future__ import absolute_import

import copy

import pytest
from pydantic import ValidationError

from sagemaker.ai_registry.data_preparer.auto_labeling import shapes as S
from sagemaker.ai_registry.data_preparer.auto_labeling.operators.job import request as LR

# Object path -> the keys the container and the service accept there.
CONFIG_KEYS = {
    "": (
        "TextFields",
        "Demos",
        "EvaluationData",
        "Scoring",
        "Routing",
        "Confidence",
        "Optimizer",
        "Review",
        "ImageField",
        "Detection",
        "ImageQuality",
        "ImageEmbedding",
        "TrainedVote",
        "Masks",
        "Ner",
        "SourceAgreement",
    ),
    "SourceAgreement": ("Neighbours", "MinShare", "MinPrecision"),
    "ImageField": ("Field", "S3Prefix", "Residency"),
    "Detection": ("MatchIoU",),
    "ImageQuality": ("Gate",),
    "ImageEmbedding": ("ModelId", "GroupField", "ShiftCheck", "KeptSample"),
    "Demos": ("S3Uri", "ImageRetrieval"),
    "Demos.ImageRetrieval": ("PerClass",),
    "TrainedVote": ("Role", "MinGoldRows", "JuryOn"),
    "Masks": (
        "Field",
        "Format",
        "GoldField",
        "IoUThreshold",
        "MaxPixels",
        "MaxPolygonPoints",
        "Judge",
        "Corrector",
        "ClassView",
        "ClassHintField",
    ),
    "Ner": ("Offsets", "AllowOverlap", "MultiType"),
    "EvaluationData": ("LabelField", "S3Uri", "DatasetArn"),
    "Scoring": (
        "Target",
        "Reruns",
        "SubgroupField",
        "PriorTries",
        "CutoffQuantiles",
        "PerClassCheck",
    ),
    "Scoring.Reruns": ("MaxAttempts",),
    "Routing": (
        "ReviewDatasetName",
        "Split",
        "HumanVerify",
        "SplitTemplate",
        "ReviewContradictedLabels",
    ),
    "Routing.ReviewContradictedLabels": ("Share", "MinRows", "MinCalls", "Folds"),
    "Confidence": ("Method", "Estimator", "Models", "Recalibration", "FloorBypass"),
    "Confidence.Models[]": ("ModelId", "ReasoningEffort"),
    "Optimizer": ("Mode", "TeacherModel", "Seed", "Parser", "Elicitation"),
    "Optimizer.TeacherModel": ("ModelId", "ReasoningEffort"),
    "Review": (
        "LabelField",
        "Scope",
        "PredictionsS3Uris",
        "RulesS3Uri",
        "JudgeModels",
        "JudgeScope",
        "MaxJudgeRows",
        "EstimateOnly",
    ),
    "Review.JudgeModels[]": ("ModelId", "ReasoningEffort"),
}

_GOLD = {"LabelField": "gt_label", "S3Uri": "s3://bkt/gold.jsonl"}
_IMAGE = {"Field": "image", "S3Prefix": "s3://bkt/images/"}

# (Type, Config) pairs that together set every key of CONFIG_KEYS. Keys that cannot share
# one request (PriorTries and Reruns, PerClassCheck and Masks, ...) sit in different ones.
DOCUMENTS = {
    "image_vote": (
        "labeling.classification",
        {
            "TextFields": [],
            "ImageField": dict(_IMAGE, Residency="Any"),
            "ImageQuality": {"Gate": "fixed"},
            "ImageEmbedding": {
                "ModelId": "amazon.titan-embed-image-v1",
                "GroupField": "site",
                "ShiftCheck": "Withhold",
                "KeptSample": 50,
            },
            "TrainedVote": {"Role": "agree", "MinGoldRows": 300, "JuryOn": "all"},
            "EvaluationData": _GOLD,
            "Routing": {
                "ReviewDatasetName": "review",
                "Split": "ConflictFirst",
                "HumanVerify": True,
            },
            "Scoring": {"Target": 0.9, "Reruns": {"MaxAttempts": 3}, "SubgroupField": "scanner"},
        },
    ),
    "image_demos": (
        "labeling.classification",
        {
            "TextFields": [],
            "ImageField": _IMAGE,
            "Demos": {"ImageRetrieval": {"PerClass": 2}},
            "EvaluationData": _GOLD,
            "Routing": {"ReviewDatasetName": "review"},
            "Scoring": {
                "Target": 0.9,
                "PriorTries": 4,
                "CutoffQuantiles": [0.3, 0.5],
                "PerClassCheck": "QueueMix",
            },
        },
    ),
    "source_agreement": (
        "labeling.classification",
        {
            "TextFields": [],
            "ImageField": _IMAGE,
            "SourceAgreement": {"Neighbours": [10, 20], "MinShare": 0.7, "MinPrecision": 0.955},
            "EvaluationData": _GOLD,
            "Routing": {
                "ReviewDatasetName": "review",
                "ReviewContradictedLabels": {
                    "Share": 0.25,
                    "MinRows": 5,
                    "MinCalls": 10,
                    "Folds": 5,
                },
            },
            "Scoring": {"Target": 0.9},
        },
    ),
    "masks": (
        "labeling.classification",
        {
            "TextFields": [],
            "ImageField": _IMAGE,
            "Masks": {
                "Field": "mask",
                "Format": "polygon",
                "GoldField": "gold_mask",
                "IoUThreshold": 0.7,
                "MaxPixels": 4_000_000,
                "MaxPolygonPoints": 500,
                "Judge": "sam_agreement",
                "Corrector": "none",
                "ClassView": "overlay",
                "ClassHintField": "supplied_class",
            },
            "EvaluationData": _GOLD,
            "Routing": {"ReviewDatasetName": "review"},
            "Scoring": {"Target": 0.9},
        },
    ),
    "detection": (
        "labeling.detection",
        {"TextFields": [], "ImageField": _IMAGE, "Detection": {"MatchIoU": 0.5}},
    ),
    "ner": (
        "labeling.ner",
        {
            "TextFields": ["text"],
            "Ner": {"Offsets": True, "AllowOverlap": True, "MultiType": True},
            "EvaluationData": {
                "LabelField": "gt_label",
                "DatasetArn": "arn:aws:sagemaker:us-west-2:111122223333:hub-content/h/DataSet/gold/1",
            },
            "Routing": {
                "ReviewDatasetName": "review",
                "Split": "ConflictFirst",
                "SplitTemplate": "EntityLayers",
            },
            "Scoring": {"Target": 0.9},
        },
    ),
    "text_confidence": (
        "labeling.classification",
        {
            "TextFields": ["text"],
            "Demos": {"S3Uri": "s3://bkt/demos.jsonl"},
            "EvaluationData": _GOLD,
            "Routing": {"ReviewDatasetName": "review"},
            "Scoring": {"Target": 0.9},
            "Confidence": {
                "Method": "verbalized",
                "Estimator": "judge",
                "Models": [{"ModelId": "m1", "ReasoningEffort": "low"}],
                "FloorBypass": True,
            },
        },
    ),
    "text_recalibration": (
        "labeling.classification",
        {
            "TextFields": ["text"],
            "EvaluationData": _GOLD,
            "Routing": {"ReviewDatasetName": "review"},
            "Scoring": {"Target": 0.9},
            "Confidence": {"Method": "verbalized", "Recalibration": "platt"},
        },
    ),
    "optimizer": (
        "labeling.classification",
        {
            "TextFields": ["text"],
            "EvaluationData": _GOLD,
            "Optimizer": {
                "Mode": "protegi",
                "TeacherModel": {"ModelId": "m1", "ReasoningEffort": "high"},
                "Seed": 7,
                "Parser": "lenient",
                "Elicitation": "plain",
            },
        },
    ),
    "review": (
        "labeling.classification",
        {
            "TextFields": ["text"],
            "Review": {
                "LabelField": "gt_label",
                "Scope": "seed",
                "PredictionsS3Uris": ["s3://bkt/p1.jsonl"],
                "RulesS3Uri": "s3://bkt/rules.json",
                "JudgeModels": [{"ModelId": "m1", "ReasoningEffort": "low"}],
                "JudgeScope": "candidates",
                "MaxJudgeRows": 100,
                "EstimateOnly": True,
            },
        },
    ),
}


def _doc(type_value, config):
    return {"GenerationConfig": {"DatasetOptions": {"Type": type_value, "Config": config}}}


def _objects(config, path=""):
    """Yield (path, object) for every object of ``config``, list entries as ``path[]``."""
    yield path, config
    for key, value in config.items():
        sub = f"{path}.{key}" if path else key
        if isinstance(value, dict):
            yield from _objects(value, sub)
        elif isinstance(value, list) and value and isinstance(value[0], dict):
            for entry in value:
                yield from _objects(entry, sub + "[]")


@pytest.mark.parametrize("name", sorted(DOCUMENTS))
def test_every_key_comes_back_unchanged(name):
    type_value, config = DOCUMENTS[name]
    sent = LR.labeling_options_from_document(_doc(type_value, copy.deepcopy(config)))
    assert sent.to_dataset_options() == {"Type": type_value, "Config": config}


def test_the_documents_set_every_accepted_key():
    seen = {}
    for _, config in DOCUMENTS.values():
        for path, obj in _objects(config):
            seen.setdefault(path, set()).update(obj)
    missing = {p: sorted(set(keys) - seen.get(p, set())) for p, keys in CONFIG_KEYS.items()}
    assert {p: m for p, m in missing.items() if m} == {}
    unlisted = {p: sorted(keys - set(CONFIG_KEYS.get(p, ()))) for p, keys in seen.items()}
    assert {p: u for p, u in unlisted.items() if u} == {}


_STRAY_CASES = sorted(
    {(name, path) for name, (_, config) in DOCUMENTS.items() for path, _ in _objects(config)}
)


@pytest.mark.parametrize("name,path", _STRAY_CASES)
def test_an_untyped_key_is_refused_at_any_depth(name, path):
    type_value, config = DOCUMENTS[name]
    config = copy.deepcopy(config)
    target = dict(_objects(config))[path]
    target["ZzUntyped"] = 1
    with pytest.raises((LR.LabelingRequestError, ValidationError), match="ZzUntyped"):
        LR.labeling_options_from_document(_doc(type_value, config))


def test_scoring_without_target_is_refused_not_dropped():
    type_value, config = DOCUMENTS["text_recalibration"]
    config = copy.deepcopy(config)
    config["Scoring"] = {"SubgroupField": "site"}
    with pytest.raises(LR.LabelingRequestError, match="Scoring needs Target"):
        LR.labeling_options_from_document(_doc(type_value, config))


def test_summarization_scoring_takes_graders_only():
    config = {"TextFields": ["text"], "Scoring": {"Graders": [{"ModelId": "m1"}], "Target": 0.9}}
    with pytest.raises(LR.LabelingRequestError, match="Target"):
        LR.labeling_options_from_document(_doc("labeling.summarization", config))
    config = {"TextFields": ["text"], "Scoring": {"Graders": [{"ModelId": "m1", "Zz": 1}]}}
    with pytest.raises(LR.LabelingRequestError, match="Graders"):
        LR.labeling_options_from_document(_doc("labeling.summarization", config))


def test_the_sdk_types_every_accepted_key():
    """Each object's keys are aliases of the SDK class that carries it."""
    classes = {
        "ImageField": S.ImageField,
        "Detection": S.Detection,
        "ImageQuality": S.ImageQuality,
        "ImageEmbedding": S.ImageEmbedding,
        "Demos": S.Demos,
        "Demos.ImageRetrieval": S.ImageRetrieval,
        "TrainedVote": S.TrainedVote,
        "Masks": S.Masks,
        "Ner": S.Ner,
        "EvaluationData": S.EvaluationData,
        "Scoring": S.Scoring,
        "Scoring.Reruns": S.Reruns,
        "Routing": S.Routing,
        "Routing.ReviewContradictedLabels": S.ReviewContradictedLabels,
        "SourceAgreement": S.SourceAgreement,
        "Confidence": S.Confidence,
        "Confidence.Models[]": S.JudgeModel,
        "Optimizer": S.Optimizer,
        "Optimizer.TeacherModel": S.JudgeModel,
        "Review": S.Review,
        "Review.JudgeModels[]": S.JudgeModel,
    }
    assert set(classes) == set(CONFIG_KEYS) - {""}
    for path, cls in classes.items():
        aliases = {f.alias for f in cls.model_fields.values()}
        assert set(CONFIG_KEYS[path]) <= aliases, path


_SUMMARIZATION = {
    "TextFields": ["text"],
    "Scoring": {"Graders": [{"ModelId": "m1", "ReasoningEffort": "low"}]},
}


def test_a_summarization_request_comes_back_unchanged():
    sent = LR.labeling_options_from_document(
        _doc("labeling.summarization", copy.deepcopy(_SUMMARIZATION))
    )
    assert sent.to_dataset_options() == {
        "Type": "labeling.summarization",
        "Config": _SUMMARIZATION,
    }


def test_summarization_refuses_evaluation_data_it_would_not_send():
    config = dict(copy.deepcopy(_SUMMARIZATION), EvaluationData=_GOLD)
    with pytest.raises(LR.LabelingRequestError, match="EvaluationData"):
        LR.labeling_options_from_document(_doc("labeling.summarization", config))


def test_a_grader_given_as_a_bare_name_is_refused_by_name():
    config = {"TextFields": ["text"], "Scoring": {"Graders": ["m1"]}}
    with pytest.raises(LR.LabelingRequestError, match="Graders"):
        LR.labeling_options_from_document(_doc("labeling.summarization", config))


@pytest.mark.parametrize(
    "scoring", [{}, {"PerClassCheck": True}, {"Target": None, "SubgroupField": "site"}]
)
def test_any_scoring_without_target_is_refused(scoring):
    type_value, config = DOCUMENTS["text_recalibration"]
    config = dict(copy.deepcopy(config), Scoring=scoring)
    config.pop("Confidence")
    with pytest.raises(LR.LabelingRequestError, match="Scoring"):
        LR.labeling_options_from_document(_doc(type_value, config))


# (document, dotted path, empty value): an empty object or list where the caller set one.
_EMPTIES = [
    ("text_recalibration", "Routing", {}),
    ("text_recalibration", "EvaluationData", {}),
    ("text_recalibration", "Confidence", {}),
    ("optimizer", "Optimizer", {}),
    ("image_vote", "ImageField", {}),
    ("image_vote", "Scoring.Reruns", {}),
    ("text_confidence", "Confidence.Models", []),
    ("review", "Review.JudgeModels", []),
]


@pytest.mark.parametrize("name,path,empty", _EMPTIES)
def test_an_empty_object_or_list_is_refused_not_dropped(name, path, empty):
    type_value, config = DOCUMENTS[name]
    config = copy.deepcopy(config)
    *parents, last = path.split(".")
    target = config
    for key in parents:
        target = target[key]
    target[last] = empty
    with pytest.raises((LR.LabelingRequestError, ValidationError)):
        LR.labeling_options_from_document(_doc(type_value, config))


def test_an_empty_review_is_a_review_only_job_with_defaults():
    config = {"TextFields": ["text"], "Review": {}}
    sent = LR.labeling_options_from_document(_doc("labeling.classification", config))
    assert sent.to_dataset_options()["Config"] == config


def test_graders_on_a_gold_scored_task_are_refused():
    type_value, config = DOCUMENTS["text_recalibration"]
    config = copy.deepcopy(config)
    config["Scoring"]["Graders"] = [{"ModelId": "m1"}]
    with pytest.raises(LR.LabelingRequestError, match="Graders"):
        LR.labeling_options_from_document(_doc(type_value, config))


def test_lost_keys_names_each_missing_path():
    sent = {"A": {"B": 1, "C": None}, "L": [{"M": 1}, {"M": 2}], "R": {"Attempt": 1}}
    built = {"A": {}, "L": [{}]}
    assert LR._lost_keys(sent, built) == ["A.B", "L[1:]", "L[0].M", "R"]
    reruns = {"Scoring": {"Reruns": {"MaxAttempts": 2, "Attempt": 1}}}
    assert LR._lost_keys(reruns, {"Scoring": {"Reruns": {"MaxAttempts": 2}}}) == []


@pytest.mark.parametrize("value", [True, False, "QueueMix"])
def test_per_class_check_takes_a_boolean_or_queue_mix(value):
    type_value, config = DOCUMENTS["image_demos"]
    config = copy.deepcopy(config)
    config["Scoring"]["PerClassCheck"] = value
    sent = LR.labeling_options_from_document(_doc(type_value, config))
    assert sent.to_dataset_options()["Config"]["Scoring"]["PerClassCheck"] == value


@pytest.mark.parametrize("value", ["queuemix", "Other", 1])
def test_per_class_check_refuses_another_value(value):
    type_value, config = DOCUMENTS["image_demos"]
    config = copy.deepcopy(config)
    config["Scoring"]["PerClassCheck"] = value
    with pytest.raises((LR.LabelingRequestError, ValidationError)):
        LR.labeling_options_from_document(_doc(type_value, config))


def test_the_new_routing_and_image_keys_are_off_by_default():
    """A document that sets none of them sends none of them."""
    type_value, config = DOCUMENTS["text_recalibration"]
    sent = LR.labeling_options_from_document(_doc(type_value, copy.deepcopy(config)))
    out = sent.to_dataset_options()["Config"]
    assert "SourceAgreement" not in out
    assert out["Routing"] == {"ReviewDatasetName": "review"}


@pytest.mark.parametrize(
    "path,value",
    [
        ("Routing.SplitTemplate", "LabelForm"),
        ("Routing.ReviewContradictedLabels", {"Share": 0}),
        ("Routing.ReviewContradictedLabels", {"Folds": 1}),
    ],
)
def test_a_bad_new_routing_value_is_refused(path, value):
    type_value, config = DOCUMENTS["ner"]
    config = copy.deepcopy(config)
    if path == "Routing.ReviewContradictedLabels":
        type_value, config = DOCUMENTS["source_agreement"]
        config = copy.deepcopy(config)
    config["Routing"][path.split(".")[1]] = value
    with pytest.raises((LR.LabelingRequestError, ValidationError)):
        LR.labeling_options_from_document(_doc(type_value, config))


def test_a_grader_with_target_tokens_per_minute_is_refused():
    # The service refuses TargetTokensPerMinute on Scoring.Graders[]; reading it back must not drop it silently.
    config = copy.deepcopy(_SUMMARIZATION)
    config["Scoring"]["Graders"][0]["TargetTokensPerMinute"] = 1000
    with pytest.raises(LR.LabelingRequestError, match="does not accept TargetTokensPerMinute"):
        LR.labeling_options_from_document(_doc("labeling.summarization", config))


@pytest.mark.parametrize("kind", ["ner", "text_recalibration"])
def test_label_studio_is_a_split_template_for_ner_and_text_classification(kind):
    type_value, config = DOCUMENTS[kind]
    config = copy.deepcopy(config)
    assert "ImageField" not in config
    config["Routing"]["Split"] = "ConflictFirst"
    config["Routing"]["SplitTemplate"] = "LabelStudio"
    sent = LR.labeling_options_from_document(_doc(type_value, copy.deepcopy(config)))
    assert sent.to_dataset_options()["Config"]["Routing"] == config["Routing"]


@pytest.mark.parametrize("kind", ["source_agreement", "image_vote", "masks"])
def test_label_studio_is_refused_on_an_image_classification_job(kind):
    # The service refuses SplitTemplate LabelStudio when ImageField is set; reading it back must too.
    type_value, config = DOCUMENTS[kind]
    config = copy.deepcopy(config)
    assert "ImageField" in config
    config.setdefault("Routing", {"ReviewDatasetName": "review"})
    config["Routing"]["Split"] = "ConflictFirst"
    config["Routing"]["SplitTemplate"] = "LabelStudio"
    with pytest.raises(ValidationError, match="refuses it when ImageField is set"):
        LR.labeling_options_from_document(_doc(type_value, config))


def test_split_template_and_contradicted_labels_need_their_task():
    type_value, config = DOCUMENTS["source_agreement"]
    config = copy.deepcopy(config)
    config["Routing"]["Split"] = "ConflictFirst"
    config["Routing"]["SplitTemplate"] = "EntityForm"
    with pytest.raises((LR.LabelingRequestError, ValidationError), match="NER"):
        LR.labeling_options_from_document(_doc(type_value, config))
    type_value, config = DOCUMENTS["ner"]
    config = copy.deepcopy(config)
    config["Routing"]["ReviewContradictedLabels"] = {}
    with pytest.raises((LR.LabelingRequestError, ValidationError), match="classification"):
        LR.labeling_options_from_document(_doc(type_value, config))


def test_source_agreement_needs_the_image_gold_and_routing():
    type_value, config = DOCUMENTS["source_agreement"]
    config = copy.deepcopy(config)
    del config["Routing"]
    with pytest.raises((LR.LabelingRequestError, ValidationError), match="source_agreement"):
        LR.labeling_options_from_document(_doc(type_value, config))


@pytest.mark.parametrize(
    "value", [{"Neighbours": []}, {"Neighbours": [5, 5]}, {"MinShare": 0}, {"MinPrecision": 1}]
)
def test_a_bad_source_agreement_value_is_refused(value):
    type_value, config = DOCUMENTS["source_agreement"]
    config = copy.deepcopy(config)
    config["SourceAgreement"] = value
    with pytest.raises((LR.LabelingRequestError, ValidationError)):
        LR.labeling_options_from_document(_doc(type_value, config))
