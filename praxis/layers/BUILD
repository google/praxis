# coding=utf-8
# Copyright 2022 The Pax Authors.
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

# Description:
#   Praxis layers. The public API is defined in __init__.py.

load("//third_party/bazel_rules/rules_python/python:py_library.bzl", "py_library")
load("//third_party/bazel_rules/rules_python/python:py_test.bzl", "py_test")
load("//praxis:build-visibility.bzl", "JAX_VISIBILITY")

licenses(["notice"])

package(
    default_applicable_licenses = ["//praxis:license"],
    default_visibility = JAX_VISIBILITY,
)

py_library(
    name = "layers",
    srcs = ["__init__.py"],
    type_checking = True,
    deps = [
        ":activations",
        ":adapters",
        ":attentions",
        ":augmentations",
        ":base_ops",
        ":bregman",
        ":checkpoint_policy",
        ":conformers",
        ":convolutions",
        ":einsum",
        ":embedding_softmax",
        ":frnn",
        ":grouped_query_attention",
        ":linears",
        ":losses",
        ":mobilenet",
        ":models",
        ":ngrammer",
        ":normalizations",
        ":pipeline",
        ":poolings",
        ":quantizer",
        ":repeats",
        ":resnets",
        ":rnn_cell",
        ":sequential",
        ":spectrum_augmenter",
        ":ssm",
        ":ssm_transformers",
        ":stochastics",
        ":transformer_models",
        ":transformers",
        ":vanillanets",
        ":vits",
    ],
)

py_library(
    name = "activations",
    srcs = ["activations.py"],
    type_checking = True,
    deps = [
        # Implicit jax dependency.
        "//praxis:base_layer",
        "//praxis:pytypes",
    ],
)

py_test(
    name = "activations_test",
    srcs = ["activations_test.py"],
    type_checking = True,
    deps = [
        ":activations",
        # Implicit absl.testing.absltest dependency.
        # Implicit upb python proto dependency.
        # Implicit jax dependency.
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis:test_utils",
    ],
)

py_library(
    name = "adapters",
    srcs = ["adapters.py"],
    type_checking = True,
    deps = [
        ":activations",
        ":normalizations",
        ":transformers",
        # Implicit fiddle dependency.
        # Implicit jax dependency.
        "//praxis:asserts",
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis:py_utils",
        "//praxis:pytypes",
    ],
)

py_library(
    name = "gpu_fast_attention",
    srcs = ["gpu_fast_attention.py"],
    type_checking = True,
    visibility = JAX_VISIBILITY,
    deps = [
        ":attentions",
        ":grouped_query_attention",
        # Implicit jax dependency.
        # Implicit numpy dependency.
        "//praxis:asserts",
        "//praxis:base_layer",
        "//praxis:pytypes",
    ],
)

py_library(
    name = "attentions",
    srcs = ["attentions.py"],
    type_checking = True,
    deps = [
        ":base_ops",
        ":embedding_softmax",
        ":stochastics",
        # Implicit absl.logging dependency.
        # Implicit flax.core dependency.
        # Implicit jax dependency.
        # Implicit numpy dependency.
        "//praxis:asserts",
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis:py_utils",
        "//praxis:pytypes",
    ],
)

py_library(
    name = "grouped_query_attention",
    srcs = ["grouped_query_attention.py"],
    type_checking = True,
    deps = [
        ":einsum",
        ":sharding",
        # Implicit flax.core dependency.
        # Implicit jax dependency.
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis:py_utils",
        "//praxis:pytypes",
    ],
)

py_test(
    name = "grouped_query_attention_test",
    srcs = ["grouped_query_attention_test.py"],
    env = {"XLA_FLAGS": "--xla_force_host_platform_device_count=4"},
    type_checking = True,
    deps = [
        ":grouped_query_attention",
        # Implicit absl.testing.absltest dependency.
        # Implicit absl.testing.parameterized dependency.
        # Implicit jax dependency.
        # Implicit numpy dependency.
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis:py_utils",
        "//praxis:test_utils",
    ],
)

py_library(
    name = "augmentations",
    srcs = ["augmentations.py"],
    type_checking = True,
    deps = [
        # Implicit jax dependency.
        "//praxis:base_layer",
        "//praxis:py_utils",
        "//praxis:pytypes",
    ],
)

py_library(
    name = "base_ops",
    srcs = ["base_ops.py"],
    type_checking = True,
    deps = [
        # Implicit jax dependency.
        "//praxis:base_layer",
        "//praxis:pytypes",
    ],
)

py_library(
    name = "bregman",
    srcs = ["bregman.py"],
    type_checking = True,
    deps = [
        # Implicit jax dependency.
        "//praxis:base_layer",
        "//praxis:pytypes",
    ],
)

py_library(
    name = "chunk",
    srcs = ["chunk.py"],
    type_checking = True,
    deps = [
        # Implicit jax dependency.
        "//praxis:pytypes",
    ],
)

py_test(
    name = "chunk_test",
    srcs = ["chunk_test.py"],
    type_checking = True,
    deps = [
        ":chunk",
        # Implicit absl.testing.absltest dependency.
        # Implicit absl.testing.parameterized dependency.
        # Implicit upb python proto dependency.
        # Implicit numpy dependency.
        "//praxis:test_utils",
    ],
)

py_library(
    name = "convolutions",
    srcs = ["convolutions.py"],
    type_checking = True,
    deps = [
        ":activations",
        ":linears",
        ":normalizations",
        ":stochastics",
        # Implicit jax dependency.
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis:py_utils",
        "//praxis:pytypes",
    ],
)

py_library(
    name = "einsum",
    srcs = ["einsum.py"],
    type_checking = True,
    deps = [
        ":base_ops",
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis:pytypes",
    ],
)

py_test(
    name = "einsum_test",
    size = "large",
    srcs = ["einsum_test.py"],
    type_checking = True,
    deps = [
        ":einsum",
        # Implicit absl.testing.absltest dependency.
        # Implicit absl.testing.parameterized dependency.
        # Implicit upb python proto dependency.
        # Implicit jax dependency.
        # Implicit numpy dependency.
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis:test_utils",
    ],
)

py_library(
    name = "embedding_softmax",
    srcs = ["embedding_softmax.py"],
    type_checking = True,
    deps = [
        ":activations",
        ":base_ops",
        ":chunk",
        ":linears",
        # Implicit flax.core dependency.
        # Implicit jax dependency.
        # Implicit numpy dependency.
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis:py_utils",
        "//praxis:pytypes",
    ],
)

py_library(
    name = "frnn",
    srcs = ["frnn.py"],
    type_checking = True,
    deps = [
        ":rnn_cell",
        # Implicit flax.core dependency.
        # Implicit jax dependency.
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis:py_utils",
        "//praxis:pytypes",
    ],
)

py_library(
    name = "glam",
    srcs = ["glam.py"],
    type_checking = True,
    deps = [
        ":activations",
        ":attentions",
        ":checkpoint_policy",
        ":embedding_softmax",
        ":normalizations",
        ":transformer_models",
        ":transformers",
        # Implicit fiddle dependency.
        "//praxis:pax_fiddle",
    ],
)

py_library(
    name = "linears",
    srcs = ["linears.py"],
    type_checking = True,
    deps = [
        ":activations",
        ":base_ops",
        # Implicit jax dependency.
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis:py_utils",
        "//praxis:pytypes",
    ],
)

py_library(
    name = "losses",
    srcs = ["losses.py"],
    type_checking = True,
    deps = [
        # Implicit jax_bitempered_loss dependency.
        # Implicit jax dependency.
        "//praxis:base_layer",
        "//praxis:pytypes",
    ],
)

py_library(
    name = "models",
    srcs = ["models.py"],
    type_checking = True,
    deps = [
        ":augmentations",
        ":embedding_softmax",
        ":linears",
        ":resnets",
        ":transformer_models",
        # Implicit absl.logging dependency.
        # Implicit clu.metrics dependency.
        # Implicit jax dependency.
        # Implicit numpy dependency.
        "//praxis:asserts",
        "//praxis:base_input",
        "//praxis:base_layer",
        "//praxis:base_model",
        "//praxis:beam_search",
        "//praxis:decoder_hparams",
        "//praxis:decoder_utils",
        "//praxis:flat_beam_search",
        "//praxis:metric_utils",
        "//praxis:pax_fiddle",
        "//praxis:py_utils",
        "//praxis:pytypes",
        "//praxis:sample_decode",
    ],
)

py_library(
    name = "ngrammer",
    srcs = ["ngrammer.py"],
    type_checking = True,
    deps = [
        ":bregman",
        ":embedding_softmax",
        ":normalizations",
        # Implicit jax dependency.
        "//praxis:asserts",
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis:py_utils",
        "//praxis:pytypes",
        # Implicit sympy dependency.
    ],
)

py_library(
    name = "normalizations",
    srcs = ["normalizations.py"],
    type_checking = True,
    deps = [
        # Implicit jax dependency.
        "//praxis:asserts",
        "//praxis:base_layer",
        "//praxis:py_utils",
        "//praxis:pytypes",
    ],
)

py_library(
    name = "objectives",
    srcs = [
        "ctc_objectives.py",
        "quantizer_objectives.py",
    ],
    type_checking = True,
    deps = [
        # Implicit jax dependency.
        # Implicit numpy dependency.
        # Implicit optax dependency.
        "//praxis:pytypes",
    ],
)

py_library(
    name = "ssm",
    srcs = ["ssm.py"],
    type_checking = True,
    deps = [
        # Implicit jax dependency.
        "//praxis:base_layer",
        "//praxis:py_utils",
        "//praxis:pytypes",
    ],
)

py_library(
    name = "ssm_transformers",
    srcs = ["ssm_transformers.py"],
    type_checking = True,
    deps = [
        ":activations",
        ":checkpoint_policy",
        ":linears",
        ":ssm",
        ":stats",
        ":stochastics",
        ":transformers",
        # Implicit absl.logging dependency.
        # Implicit jax dependency.
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis:py_utils",
        "//praxis:pytypes",
    ],
)

py_test(
    name = "ssm_transformers_test",
    size = "large",
    srcs = ["ssm_transformers_test.py"],
    shard_count = 20,
    type_checking = True,
    deps = [
        ":attentions",
        ":ssm_transformers",
        # Implicit absl.logging dependency.
        # Implicit absl.testing.absltest dependency.
        # Implicit absl.testing.parameterized dependency.
        # Implicit upb python proto dependency.
        # Implicit jax dependency.
        # Implicit numpy dependency.
        "//praxis:base_hyperparams",
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis:py_utils",
        "//praxis:test_utils",
        # Implicit tensorflow_no_contrib dependency.
    ],
)

py_library(
    name = "stats",
    srcs = ["stats.py"],
    type_checking = True,
    deps = [
        # Implicit jax dependency.
        "//praxis:py_utils",
        "//praxis:pytypes",
    ],
)

py_test(
    name = "stats_test",
    srcs = ["stats_test.py"],
    type_checking = True,
    deps = [
        ":stats",
        # Implicit absl.testing.absltest dependency.
        # Implicit upb python proto dependency.
        # Implicit jax dependency.
        # Implicit numpy dependency.
        "//praxis:test_utils",
    ],
)

py_library(
    name = "pipeline",
    srcs = ["pipeline.py"],
    type_checking = True,
    deps = [
        ":checkpoint_policy",
        # Implicit flax.core dependency.
        # Implicit jax dependency.
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis:py_utils",
        "//praxis:pytypes",
    ],
)

py_library(
    name = "poolings",
    srcs = ["poolings.py"],
    type_checking = True,
    deps = [
        # Implicit jax dependency.
        "//praxis:asserts",
        "//praxis:base_layer",
        "//praxis:py_utils",
        "//praxis:pytypes",
    ],
)

py_library(
    name = "quantizer",
    srcs = ["quantizer.py"],
    type_checking = True,
    deps = [
        ":linears",
        ":objectives",
        # Implicit jax dependency.
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis:py_utils",
        "//praxis:pytypes",
    ],
)

py_library(
    name = "repeats",
    srcs = ["repeats.py"],
    type_checking = True,
    deps = [
        ":checkpoint_policy",
        # Implicit flax.core dependency.
        # Implicit jax dependency.
        "//praxis:asserts",
        "//praxis:base_layer",
        "//praxis:flax_utils",
        "//praxis:pax_fiddle",
        "//praxis:py_utils",
        "//praxis:pytypes",
    ],
)

py_test(
    name = "repeats_test",
    srcs = ["repeats_test.py"],
    type_checking = True,
    deps = [
        ":linears",
        ":repeats",
        # Implicit absl.testing.absltest dependency.
        # Implicit absl.testing.parameterized dependency.
        # Implicit upb python proto dependency.
        # Implicit jax dependency.
        # Implicit numpy dependency.
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis:py_utils",
        "//praxis:test_utils",
        "//praxis/layers/quantization:linears",
        "//praxis/layers/quantization/sparsity:sparsity_hparams",
        "//praxis/layers/quantization/sparsity:sparsity_modes",
    ],
)

py_library(
    name = "mobilenet",
    srcs = ["mobilenet.py"],
    type_checking = True,
    deps = [
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis:py_utils",
        "//praxis:pytypes",
        "//praxis/layers:activations",
        "//praxis/layers:convolutions",
        "//praxis/layers:linears",
        "//praxis/layers:normalizations",
        "//praxis/layers:poolings",
        "//praxis/layers:sequential",
    ],
)

py_library(
    name = "resnets",
    srcs = ["resnets.py"],
    type_checking = True,
    deps = [
        ":activations",
        ":convolutions",
        ":normalizations",
        ":poolings",
        ":stochastics",
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis:py_utils",
        "//praxis:pytypes",
    ],
)

py_library(
    name = "spectrum_augmenter",
    srcs = ["spectrum_augmenter.py"],
    type_checking = True,
    deps = [
        # Implicit jax dependency.
        "//praxis:base_layer",
        "//praxis:py_utils",
        "//praxis:pytypes",
    ],
)

py_test(
    name = "spectrum_augmenter_test",
    srcs = ["spectrum_augmenter_test.py"],
    type_checking = True,
    deps = [
        ":spectrum_augmenter",
        # Implicit absl.testing.absltest dependency.
        # Implicit absl.testing.parameterized dependency.
        # Implicit upb python proto dependency.
        # Implicit jax dependency.
        # Implicit numpy dependency.
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis:test_utils",
    ],
)

py_library(
    name = "rnn_cell",
    srcs = ["rnn_cell.py"],
    type_checking = True,
    deps = [
        # Implicit jax dependency.
        "//praxis:asserts",
        "//praxis:base_layer",
        "//praxis:py_utils",
        "//praxis:pytypes",
    ],
)

py_library(
    name = "vanillanets",
    srcs = ["vanillanets.py"],
    type_checking = True,
    deps = [
        ":convolutions",
        ":poolings",
        # Implicit jax dependency.
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis:py_utils",
        "//praxis:pytypes",
    ],
)

py_test(
    name = "vanillanets_test",
    srcs = ["vanillanets_test.py"],
    type_checking = True,
    deps = [
        ":poolings",
        ":vanillanets",
        # Implicit absl.testing.absltest dependency.
        # Implicit absl.testing.parameterized dependency.
        # Implicit upb python proto dependency.
        # Implicit jax dependency.
        # Implicit numpy dependency.
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
    ],
)

py_library(
    name = "stochastics",
    srcs = ["stochastics.py"],
    type_checking = True,
    deps = [
        # Implicit jax dependency.
        "//praxis:base_layer",
        "//praxis:py_utils",
        "//praxis:pytypes",
    ],
)

py_library(
    name = "sequential",
    srcs = ["sequential.py"],
    type_checking = True,
    deps = [
        "//praxis:base_layer",
    ],
)

py_library(
    name = "test_layers",
    testonly = True,
    srcs = ["test_layers.py"],
    type_checking = True,
    deps = [
        ":linears",
        ":normalizations",
        ":transformers",
        # Implicit clu.metrics dependency.
        # Implicit jax dependency.
        "//praxis:base_layer",
        "//praxis:base_model",
        "//praxis:pax_fiddle",
        "//praxis:py_utils",
        "//praxis:pytypes",
    ],
)

py_test(
    name = "adapters_test",
    srcs = ["adapters_test.py"],
    type_checking = True,
    deps = [
        ":adapters",
        ":normalizations",
        ":transformers",
        # Implicit absl.testing.absltest dependency.
        # Implicit absl.testing.parameterized dependency.
        # Implicit upb python proto dependency.
        # Implicit jax dependency.
        # Implicit lingvo.core.cluster_factory dependency.
        # Implicit lingvo.core.layers dependency.
        # Implicit numpy dependency.
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis:py_utils",
        "//praxis:test_utils",
        # Implicit tensorflow_no_contrib dependency.
    ],
)

py_test(
    name = "conformers_test",
    srcs = ["conformers_test.py"],
    type_checking = True,
    deps = [
        ":attentions",
        ":conformers",
        # Implicit absl.testing.absltest dependency.
        # Implicit absl.testing.parameterized dependency.
        # Implicit upb python proto dependency.
        # Implicit jax dependency.
        # Implicit lingvo.core.cluster_factory dependency.
        # Implicit lingvo.core.conformer_layer dependency.
        # Implicit numpy dependency.
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis:py_utils",
        "//praxis:test_utils",
        # Implicit tensorflow_no_contrib dependency.
    ],
)

py_library(
    name = "conformers",
    srcs = ["conformers.py"],
    type_checking = True,
    deps = [
        ":activations",
        ":attentions",
        ":convolutions",
        ":normalizations",
        ":stochastics",
        ":transformers",
        # Implicit fiddle dependency.
        # Implicit jax dependency.
        "//praxis:asserts",
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis:py_utils",
    ],
)

py_library(
    name = "checkpoint_policy",
    srcs = ["checkpoint_policy.py"],
    type_checking = True,
    deps = [
        # Implicit jax dependency.
    ],
)

py_library(
    name = "transformers",
    srcs = ["transformers.py"],
    type_checking = True,
    deps = [
        ":activations",
        ":attentions",
        ":base_ops",
        ":checkpoint_policy",
        ":linears",
        ":normalizations",
        ":pipeline",
        ":repeats",
        ":stats",
        ":stochastics",
        # Implicit absl.logging dependency.
        # Implicit flax.core dependency.
        # Implicit jax dependency.
        # Implicit numpy dependency.
        "//praxis:base_layer",
        "//praxis:gshard_utils",
        "//praxis:pax_fiddle",
        "//praxis:py_utils",
        "//praxis:pytypes",
    ],
)

py_library(
    name = "transformer_models",
    srcs = ["transformer_models.py"],
    type_checking = True,
    deps = [
        ":attentions",
        ":embedding_softmax",
        ":multi_query_attention",
        ":normalizations",
        ":transformers",
        # Implicit fiddle dependency.
        # Implicit jax dependency.
        "//praxis:asserts",
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis:py_utils",
        "//praxis:pytypes",
    ],
)

py_test(
    name = "vits_test",
    srcs = ["vits_test.py"],
    type_checking = True,
    deps = [
        ":activations",
        ":embedding_softmax",
        ":poolings",
        ":transformers",
        ":vits",
        # Implicit absl.testing.absltest dependency.
        # Implicit absl.testing.parameterized dependency.
        # Implicit upb python proto dependency.
        # Implicit jax dependency.
        # Implicit numpy dependency.
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis:py_utils",
        "//praxis:test_utils",
    ],
)

py_test(
    name = "attentions_test",
    srcs = ["attentions_test.py"],
    shard_count = 2,
    type_checking = True,
    deps = [
        ":attentions",
        # Implicit absl.logging dependency.
        # Implicit absl.testing.absltest dependency.
        # Implicit absl.testing.parameterized dependency.
        # Implicit upb python proto dependency.
        # Implicit jax dependency.
        # Implicit lingvo.core.batch_major_attention dependency.
        # Implicit numpy dependency.
        "//praxis:base_layer",
        "//praxis:decoder_utils",
        "//praxis:pax_fiddle",
        "//praxis:py_utils",
        "//praxis:test_utils",
        # Implicit tensorflow_no_contrib dependency.
    ],
)

py_test(
    name = "augmentations_test",
    srcs = ["augmentations_test.py"],
    type_checking = True,
    deps = [
        ":augmentations",
        # Implicit absl.logging dependency.
        # Implicit absl.testing.absltest dependency.
        # Implicit upb python proto dependency.
        # Implicit jax dependency.
        # Implicit numpy dependency.
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis:test_utils",
    ],
)

py_test(
    name = "bregman_test",
    srcs = ["bregman_test.py"],
    type_checking = True,
    deps = [
        ":bregman",
        # Implicit absl.testing.absltest dependency.
        # Implicit absl.testing.parameterized dependency.
        # Implicit upb python proto dependency.
        # Implicit jax dependency.
        # Implicit numpy dependency.
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis:py_utils",
        "//praxis:test_utils",
    ],
)

py_test(
    name = "ctc_objectives_test",
    srcs = ["ctc_objectives_test.py"],
    type_checking = True,
    deps = [
        ":objectives",
        # Implicit absl.testing.absltest dependency.
        # Implicit upb python proto dependency.
        # Implicit jax dependency.
        # Implicit jax.experimental.jax2tf dependency.
        # Implicit numpy dependency.
        # Implicit optax dependency.
        "//praxis:py_utils",
        "//praxis:pytypes",
        "//praxis:test_utils",
        # Implicit tensorflow_no_contrib dependency.
    ],
)

py_test(
    name = "embedding_softmax_test",
    srcs = ["embedding_softmax_test.py"],
    shard_count = 2,
    type_checking = True,
    deps = [
        ":embedding_softmax",
        # Implicit absl.logging dependency.
        # Implicit absl.testing.absltest dependency.
        # Implicit absl.testing.parameterized dependency.
        # Implicit upb python proto dependency.
        # Implicit jax dependency.
        # Implicit lingvo.core.layers dependency.
        # Implicit numpy dependency.
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis:py_utils",
        "//praxis:test_utils",
        # Implicit tensorflow_no_contrib dependency.
    ],
)

py_test(
    name = "frnn_test",
    srcs = ["frnn_test.py"],
    type_checking = True,
    deps = [
        ":frnn",
        ":rnn_cell",
        # Implicit absl.testing.absltest dependency.
        # Implicit absl.testing.parameterized dependency.
        # Implicit upb python proto dependency.
        # Implicit jax dependency.
        # Implicit numpy dependency.
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis:py_utils",
        "//praxis:test_utils",
    ],
)

py_test(
    name = "linears_test",
    srcs = ["linears_test.py"],
    type_checking = True,
    deps = [
        ":activations",
        ":linears",
        # Implicit absl.logging dependency.
        # Implicit absl.testing.absltest dependency.
        # Implicit absl.testing.parameterized dependency.
        # Implicit flax.core dependency.
        # Implicit upb python proto dependency.
        # Implicit jax dependency.
        # Implicit lingvo.core.layers dependency.
        # Implicit numpy dependency.
        "//praxis:base_hyperparams",
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis:py_utils",
        "//praxis:pytypes",
        "//praxis:test_utils",
        # Implicit tensorflow_no_contrib dependency.
    ],
)

py_test(
    name = "shared_layers_test",
    srcs = ["shared_layers_test.py"],
    tags = ["fast_and_reliable_fiddle_integration_test"],
    type_checking = True,
    deps = [
        ":linears",
        # Implicit absl.logging dependency.
        # Implicit absl.testing.absltest dependency.
        # Implicit upb python proto dependency.
        # Implicit jax dependency.
        # Implicit numpy dependency.
        "//praxis:base_hyperparams",
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis:test_utils",
    ],
)

py_test(
    name = "models_test",
    srcs = ["models_test.py"],
    shard_count = 4,
    type_checking = True,
    deps = [
        ":attentions",
        ":embedding_softmax",
        ":mobilenet",
        ":models",
        ":ngrammer",
        ":resnets",
        ":transformer_models",
        ":transformers",
        # Implicit absl.logging dependency.
        # Implicit absl.testing.absltest dependency.
        # Implicit absl.testing.parameterized dependency.
        # Implicit upb python proto dependency.
        # Implicit jax dependency.
        # Implicit numpy dependency.
        "//praxis:base_layer",
        "//praxis:decoder_utils",
        "//praxis:pax_fiddle",
        "//praxis:py_utils",
        "//praxis:pytypes",
        "//praxis:sample_decode",
        "//praxis:test_utils",
        # Implicit tensorflow_no_contrib dependency.
    ],
)

py_test(
    name = "ngrammer_test",
    srcs = ["ngrammer_test.py"],
    type_checking = True,
    deps = [
        ":bregman",
        ":ngrammer",
        # Implicit absl.testing.absltest dependency.
        # Implicit absl.testing.parameterized dependency.
        # Implicit upb python proto dependency.
        # Implicit jax dependency.
        # Implicit lingvo.core.attention_util dependency.
        # Implicit numpy dependency.
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis:py_utils",
        "//praxis:test_utils",
        # Implicit tensorflow_no_contrib dependency.
    ],
)

py_test(
    name = "normalizations_test",
    srcs = ["normalizations_test.py"],
    type_checking = True,
    deps = [
        ":convolutions",
        ":normalizations",
        # Implicit absl.logging dependency.
        # Implicit absl.testing.absltest dependency.
        # Implicit absl.testing.parameterized dependency.
        # Implicit upb python proto dependency.
        # Implicit jax dependency.
        # Implicit lingvo.core.bn_layers dependency.
        # Implicit core.conv_layers_with_time_padding dependency.
        # Implicit lingvo.core.layers dependency.
        # Implicit numpy dependency.
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis:py_utils",
        "//praxis:test_utils",
        # Implicit tensorflow_no_contrib dependency.
    ],
)

py_test(
    name = "pipeline_gpu_test",
    srcs = ["pipeline_test.py"],
    main = "pipeline_test.py",
    shard_count = 2,
    tags = ["manual"],
    # Internal pipeline_gpu_test tags.
    deps = [
        ":attentions",
        ":normalizations",
        ":pipeline",
        ":transformers",
        # Internal GPU dependency.
        # Implicit absl.logging dependency.
        # Implicit absl.testing.absltest dependency.
        # Implicit absl.testing.parameterized dependency.
        # Implicit upb python proto dependency.
        # Implicit jax dependency.
        # Implicit numpy dependency.
        "//praxis:asserts",
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis:py_utils",
        "//praxis:test_utils",
    ],
)

# Internal pipeline_test.

py_test(
    name = "poolings_test",
    srcs = ["poolings_test.py"],
    type_checking = True,
    deps = [
        ":poolings",
        # Implicit absl.testing.absltest dependency.
        # Implicit absl.testing.parameterized dependency.
        # Implicit upb python proto dependency.
        # Implicit jax dependency.
        # Implicit lingvo.core.batch_major_attention dependency.
        # Implicit lingvo.core.layers dependency.
        # Implicit numpy dependency.
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis:test_utils",
        # Implicit tensorflow_no_contrib dependency.
    ],
)

py_test(
    name = "quantizer_test",
    srcs = ["quantizer_test.py"],
    type_checking = True,
    deps = [
        ":quantizer",
        # Implicit absl.testing.absltest dependency.
        # Implicit absl.testing.parameterized dependency.
        # Implicit upb python proto dependency.
        # Implicit jax dependency.
        # Implicit numpy dependency.
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis:test_utils",
    ],
)

py_test(
    name = "quantizer_objectives_test",
    srcs = ["quantizer_objectives_test.py"],
    type_checking = True,
    deps = [
        ":objectives",
        # Implicit absl.testing.absltest dependency.
        # Implicit upb python proto dependency.
        # Implicit jax dependency.
        # Implicit numpy dependency.
        "//praxis:test_utils",
    ],
)

py_test(
    name = "rnn_cell_test",
    srcs = ["rnn_cell_test.py"],
    type_checking = True,
    deps = [
        ":rnn_cell",
        # Implicit absl.testing.absltest dependency.
        # Implicit absl.testing.parameterized dependency.
        # Implicit upb python proto dependency.
        # Implicit jax dependency.
        # Implicit lingvo.core.py_utils dependency.
        # Implicit lingvo.core.rnn_cell dependency.
        # Implicit numpy dependency.
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis:test_utils",
        # Implicit tensorflow_no_contrib dependency.
    ],
)

py_test(
    name = "ssm_test",
    srcs = ["ssm_test.py"],
    type_checking = True,
    deps = [
        ":ssm",
        # Implicit absl.logging dependency.
        # Implicit absl.testing.absltest dependency.
        # Implicit absl.testing.parameterized dependency.
        # Implicit upb python proto dependency.
        # Implicit jax dependency.
        # Implicit numpy dependency.
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis:py_utils",
        "//praxis:test_utils",
        # Implicit tensorflow_no_contrib dependency.
    ],
)

py_test(
    name = "stochastics_test",
    srcs = ["stochastics_test.py"],
    type_checking = True,
    deps = [
        ":stochastics",
        # Implicit absl.logging dependency.
        # Implicit absl.testing.absltest dependency.
        # Implicit upb python proto dependency.
        # Implicit jax dependency.
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis:test_utils",
    ],
)

py_test(
    name = "sequential_test",
    srcs = ["sequential_test.py"],
    type_checking = True,
    deps = [
        ":sequential",
        # Implicit absl.testing.absltest dependency.
        # Implicit upb python proto dependency.
        # Implicit jax dependency.
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis:py_utils",
        "//praxis:pytypes",
        "//praxis:test_utils",
    ],
)

py_test(
    name = "transformers_test",
    size = "large",
    srcs = ["transformers_test.py"],
    shard_count = 20,
    type_checking = True,
    deps = [
        ":activations",
        ":attentions",
        ":multi_query_attention",
        ":transformers",
        # Implicit absl.logging dependency.
        # Implicit absl.testing.absltest dependency.
        # Implicit absl.testing.parameterized dependency.
        # Implicit flax.core dependency.
        # Implicit upb python proto dependency.
        # Implicit jax dependency.
        # Implicit lingvo.core.batch_major_attention dependency.
        # Implicit lingvo.core.layers_with_attention dependency.
        # Implicit numpy dependency.
        "//praxis:base_hyperparams",
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis:py_utils",
        "//praxis:test_utils",
        # Implicit tensorflow_no_contrib dependency.
    ],
)

py_test(
    name = "transformer_models_test",
    size = "large",
    srcs = ["transformer_models_test.py"],
    shard_count = 8,
    type_checking = True,
    deps = [
        ":attentions",
        ":embedding_softmax",
        ":glam",
        ":ngrammer",
        ":transformer_models",
        ":transformers",
        # Implicit absl.logging dependency.
        # Implicit absl.testing.absltest dependency.
        # Implicit absl.testing.parameterized dependency.
        # Implicit fiddle dependency.
        # Implicit upb python proto dependency.
        # Implicit jax dependency.
        # Implicit lingvo.core.gshard_builder dependency.
        # Implicit numpy dependency.
        "//praxis:base_hyperparams",
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis:py_utils",
        "//praxis:test_utils",
        # Implicit tensorflow_no_contrib dependency.
    ],
)

py_test(
    name = "transformer_models_encoder_decoder_test",
    size = "large",
    srcs = ["transformer_models_encoder_decoder_test.py"],
    shard_count = 48,
    type_checking = True,
    deps = [
        ":embedding_softmax",
        ":ngrammer",
        ":transformer_models",
        ":transformers",
        # Implicit absl.testing.absltest dependency.
        # Implicit absl.testing.parameterized dependency.
        # Implicit fiddle dependency.
        # Implicit upb python proto dependency.
        # Implicit jax dependency.
        # Implicit numpy dependency.
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis:py_utils",
        "//praxis:test_utils",
        # Implicit tensorflow_no_contrib dependency.
    ],
)

py_library(
    name = "flax_adapter",
    srcs = ["flax_adapter.py"],
    type_checking = True,
    deps = [
        # Implicit flax.core dependency.
        "//praxis:base_layer",
        "//praxis:flax_utils",
        "//praxis:pax_fiddle",
        "//praxis:pytypes",
    ],
)

py_test(
    name = "flax_adapter_test",
    srcs = ["flax_adapter_test.py"],
    type_checking = True,
    deps = [
        ":flax_adapter",
        ":normalizations",
        # Implicit absl.testing.absltest dependency.
        # Implicit fiddle dependency.
        # Implicit flax.core dependency.
        # Implicit upb python proto dependency.
        # Implicit jax dependency.
        # Implicit numpy dependency.
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis:pytypes",
        "//praxis:test_utils",
    ],
)

py_library(
    name = "vits",
    srcs = ["vits.py"],
    type_checking = True,
    deps = [
        ":activations",
        ":embedding_softmax",
        ":linears",
        ":normalizations",
        ":poolings",
        ":stochastics",
        ":transformers",
        # Implicit einops dependency.
        # Implicit jax dependency.
        # Implicit numpy dependency.
        "//praxis:base_hyperparams",
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis:py_utils",
        "//praxis:pytypes",
    ],
)

py_library(
    name = "multi_query_attention",
    srcs = ["multi_query_attention.py"],
    type_checking = True,
    deps = [
        ":attentions",
        ":base_ops",
        ":embedding_softmax",
        ":stochastics",
        # Implicit flax.core dependency.
        # Implicit jax dependency.
        "//praxis:asserts",
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis:py_utils",
        "//praxis:pytypes",
    ],
)

py_test(
    name = "multi_query_attention_test",
    srcs = ["multi_query_attention_test.py"],
    type_checking = True,
    deps = [
        ":attentions",
        ":multi_query_attention",
        # Implicit absl.logging dependency.
        # Implicit absl.testing.absltest dependency.
        # Implicit absl.testing.parameterized dependency.
        # Implicit upb python proto dependency.
        # Implicit jax dependency.
        # Implicit numpy dependency.
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis:py_utils",
        "//praxis:test_utils",
        # Implicit tensorflow_no_contrib dependency.
    ],
)

py_test(
    name = "convolutions_test",
    srcs = ["convolutions_test.py"],
    shard_count = 10,
    type_checking = True,
    deps = [
        ":activations",
        ":convolutions",
        # Implicit absl.logging dependency.
        # Implicit absl.testing.absltest dependency.
        # Implicit absl.testing.parameterized dependency.
        # Implicit upb python proto dependency.
        # Implicit jax dependency.
        # Implicit lingvo.core.cluster_factory dependency.
        # Implicit lingvo.core.conformer_layer dependency.
        # Implicit core.conv_layers_with_time_padding dependency.
        # Implicit numpy dependency.
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis:py_utils",
        "//praxis:test_utils",
        # Implicit tensorflow_no_contrib dependency.
    ],
)

py_library(
    name = "searchable",
    srcs = ["searchable.py"],
    type_checking = True,
    deps = [
        # Implicit flax.core dependency.
        # Implicit jax dependency.
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis:pytypes",
    ],
)

py_test(
    name = "searchable_test",
    srcs = ["searchable_test.py"],
    type_checking = True,
    deps = [
        ":linears",
        ":searchable",
        # Implicit absl.testing.absltest dependency.
        # Implicit upb python proto dependency.
        # Implicit jax dependency.
        "//praxis:base_hyperparams",
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis:test_utils",
    ],
)

py_library(
    name = "sharding",
    srcs = ["sharding.py"],
    type_checking = True,
    deps = [
        # Implicit jax dependency.
        "//praxis:base_layer",
        "//praxis:py_utils",
    ],
)

py_library(
    name = "grok",
    srcs = ["grok.py"],
    type_checking = True,
    deps = [
        ":activations",
        ":attentions",
        ":checkpoint_policy",
        ":embedding_softmax",
        ":multi_query_attention",
        ":normalizations",
        ":transformer_models",
        ":transformers",
        # Implicit fiddle dependency.
        "//praxis:pax_fiddle",
        "//praxis/layers/injection:fp8_nvidia_gpu",
    ],
)
