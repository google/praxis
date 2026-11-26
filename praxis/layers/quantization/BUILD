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
#   Quantization related layers. The public API is defined in __init__.py.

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
        ":attentions",
        ":conformers",
        ":convolutions",
        ":einsum",
        ":embedding_softmax",
        ":linears",
        ":multi_query_attention",
        ":ngrammer",
        ":operations",
        ":overflow_check",
        ":searchable",
    ],
)

py_library(
    name = "quantize",
    srcs = ["quantize.py"],
    type_checking = True,
    deps = [
        ":layers",
        ":quantization_hparams",
        ":utils",
        # Internal dependency for internal quantization hyper parameters.
        # Internal dependency for internal embedding quantization.
        # Internal dependency for internal quantization long seq support.
        # Internal dependency for internal embedding.
        # Implicit absl.logging dependency.
        # Implicit fiddle dependency.
        # Implicit jax dependency.
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis/layers",
    ],
)

py_test(
    name = "quantize_test",
    srcs = ["quantize_test.py"],
    type_checking = True,
    deps = [
        ":layers",
        ":quantization_hparams",
        ":quantize",
        # Implicit absl.testing.absltest dependency.
        # Implicit absl.testing.parameterized dependency.
        # Implicit upb python proto dependency.
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis:test_utils",
        "//praxis/layers",
        "//praxis/layers:embedding_softmax",
    ],
)

py_library(
    name = "attentions",
    srcs = ["attentions.py"],
    type_checking = True,
    deps = [
        ":operations",
        ":quantization_hparams",
        ":quantizer",
        ":utils",
        # Implicit absl.logging dependency.
        # Implicit fiddle dependency.
        # Implicit jax dependency.
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis:py_utils",
        "//praxis:pytypes",
        "//praxis/layers:attentions",
        "//praxis/layers:normalizations",
        "//praxis/layers/quantization/sparsity:sparsifier",
    ],
)

py_test(
    name = "attentions_test",
    srcs = ["attentions_test.py"],
    type_checking = True,
    deps = [
        ":attentions",
        ":quantization_hparams",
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
        "//praxis/layers:attentions",
    ],
)

py_library(
    name = "quantization_test_utils",
    testonly = 1,
    srcs = ["tests/test_util.py"],
    type_checking = True,
    deps = [
        "//praxis:test_utils",
    ],
)

py_test(
    name = "attention_projection_ptq_test",
    srcs = ["tests/attention_projection_ptq_test.py"],
    type_checking = True,
    deps = [
        ":attentions",
        ":quantization_hparams",
        ":quantization_test_utils",
        # Implicit absl.testing.absltest dependency.
        # Implicit absl.testing.parameterized dependency.
        # Implicit upb python proto dependency.
        # Implicit jax dependency.
        # Implicit numpy dependency.
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis/layers:attentions",
    ],
)

py_test(
    name = "attention_projection_fq_test",
    srcs = ["tests/attention_projection_fq_test.py"],
    type_checking = True,
    deps = [
        ":attentions",
        ":quantization_hparams",
        ":quantization_test_utils",
        # Implicit absl.testing.absltest dependency.
        # Implicit absl.testing.parameterized dependency.
        # Implicit upb python proto dependency.
        # Implicit jax dependency.
        # Implicit numpy dependency.
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis/layers:attentions",
    ],
)

# TODO(dhchoi) simplify test
py_test(
    name = "attention_projection_aqt_test",
    srcs = ["tests/attention_projection_aqt_test.py"],
    type_checking = True,
    deps = [
        ":attentions",
        ":quantization_hparams",
        ":quantization_test_utils",
        # Implicit absl.testing.absltest dependency.
        # Implicit absl.testing.parameterized dependency.
        # Implicit upb python proto dependency.
        # Implicit jax dependency.
        # Implicit numpy dependency.
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis/layers:attentions",
    ],
)

py_test(
    name = "combined_qkv_projection_ptq_test",
    srcs = ["tests/combined_qkv_projection_ptq_test.py"],
    type_checking = True,
    deps = [
        ":attentions",
        ":quantization_hparams",
        ":quantization_test_utils",
        # Implicit absl.testing.absltest dependency.
        # Implicit absl.testing.parameterized dependency.
        # Implicit upb python proto dependency.
        # Implicit jax dependency.
        # Implicit numpy dependency.
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis/layers:attentions",
    ],
)

py_test(
    name = "combined_qkv_projection_fq_test",
    srcs = ["tests/combined_qkv_projection_fq_test.py"],
    type_checking = True,
    deps = [
        ":attentions",
        ":quantization_hparams",
        ":quantization_test_utils",
        # Implicit absl.testing.absltest dependency.
        # Implicit absl.testing.parameterized dependency.
        # Implicit upb python proto dependency.
        # Implicit jax dependency.
        # Implicit numpy dependency.
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis/layers:attentions",
    ],
)

py_test(
    name = "combined_qkv_projection_aqt_test",
    srcs = ["tests/combined_qkv_projection_aqt_test.py"],
    type_checking = True,
    deps = [
        ":attentions",
        ":quantization_hparams",
        ":quantization_test_utils",
        # Implicit absl.testing.absltest dependency.
        # Implicit absl.testing.parameterized dependency.
        # Implicit upb python proto dependency.
        # Implicit jax dependency.
        # Implicit numpy dependency.
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis/layers:attentions",
    ],
)

py_library(
    name = "convolutions",
    srcs = ["convolutions.py"],
    type_checking = True,
    deps = [
        ":quantization_hparams",
        ":quantizer",
        # Implicit jax dependency.
        "//praxis:base_layer",
        "//praxis:pytypes",
        "//praxis/layers:convolutions",
        "//praxis/layers:normalizations",
    ],
)

py_test(
    name = "convolutions_test",
    srcs = ["convolutions_test.py"],
    type_checking = True,
    deps = [
        ":convolutions",
        ":operations",
        ":quantization_hparams",
        # Implicit absl.testing.absltest dependency.
        # Implicit absl.testing.parameterized dependency.
        # Implicit upb python proto dependency.
        # Implicit jax dependency.
        # Implicit numpy dependency.
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis:test_utils",
        "//praxis/layers:convolutions",
    ],
)

py_test(
    name = "dotproduct_attention_aqt_test",
    srcs = ["tests/dotproduct_attention_aqt_test.py"],
    shard_count = 30,
    type_checking = True,
    deps = [
        ":attentions",
        ":quantization_hparams",
        ":quantization_test_utils",
        # Implicit absl.testing.absltest dependency.
        # Implicit absl.testing.parameterized dependency.
        # Implicit upb python proto dependency.
        # Implicit jax dependency.
        # Implicit numpy dependency.
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis:py_utils",
        "//praxis/layers:attentions",
    ],
)

py_test(
    name = "linear_ptq_test",
    srcs = ["tests/linear_ptq_test.py"],
    type_checking = True,
    deps = [
        ":linears",
        ":quantization_hparams",
        ":quantization_test_utils",
        # Implicit absl.testing.absltest dependency.
        # Implicit absl.testing.parameterized dependency.
        # Implicit upb python proto dependency.
        # Implicit jax dependency.
        # Implicit numpy dependency.
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis/layers:linears",
    ],
)

py_library(
    name = "conformers",
    srcs = ["conformers.py"],
    type_checking = True,
    deps = [
        ":attentions",
        # Implicit jax dependency.
        "//praxis:pytypes",
        "//praxis/layers:attentions",
    ],
)

py_test(
    name = "conformers_test",
    srcs = ["conformers_test.py"],
    type_checking = True,
    deps = [
        ":conformers",
        ":quantization_hparams",
        # Implicit absl.testing.absltest dependency.
        # Implicit upb python proto dependency.
        # Implicit jax dependency.
        # Implicit numpy dependency.
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis:test_utils",
        "//praxis/layers:attentions",
        "//praxis/layers:conformers",
    ],
)

py_library(
    name = "linears",
    srcs = ["linears.py"],
    type_checking = True,
    deps = [
        ":operations",
        ":quantization_hparams",
        ":quantizer",
        ":utils",
        # Implicit fiddle dependency.
        # Implicit jax dependency.
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis:pytypes",
        "//praxis/layers:linears",
        "//praxis/layers:normalizations",
        "//praxis/layers/quantization/sparsity:sparsifier",
    ],
)

py_test(
    name = "linears_test",
    srcs = ["linears_test.py"],
    type_checking = True,
    deps = [
        ":linears",
        ":operations",
        ":quantization_hparams",
        ":utils",
        # Implicit absl.testing.absltest dependency.
        # Implicit absl.testing.parameterized dependency.
        # Implicit upb python proto dependency.
        # Implicit jax dependency.
        # Implicit numpy dependency.
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis:test_utils",
        "//praxis/layers:linears",
    ],
)

py_library(
    name = "einsum",
    srcs = ["einsum.py"],
    type_checking = True,
    deps = [
        ":quantizer",
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis:pytypes",
    ],
)

py_test(
    name = "einsum_test",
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
    name = "multi_query_attention",
    srcs = ["multi_query_attention.py"],
    type_checking = True,
    deps = [
        ":operations",
        ":quantization_hparams",
        ":quantizer",
        ":utils",
        # Implicit jax dependency.
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis:pytypes",
        "//praxis/layers:multi_query_attention",
    ],
)

py_test(
    name = "multi_query_attention_test",
    srcs = ["multi_query_attention_test.py"],
    type_checking = True,
    deps = [
        ":multi_query_attention",
        ":quantization_hparams",
        ":utils",
        # Implicit absl.logging dependency.
        # Implicit absl.testing.absltest dependency.
        # Implicit absl.testing.parameterized dependency.
        # Implicit upb python proto dependency.
        # Implicit jax dependency.
        # Implicit numpy dependency.
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis:test_utils",
        "//praxis/layers:multi_query_attention",
    ],
)

py_test(
    name = "one_headed_attention_projection_aqt_test",
    srcs = ["tests/one_headed_attention_projection_aqt_test.py"],
    type_checking = True,
    deps = [
        ":multi_query_attention",
        ":quantization_hparams",
        ":quantization_test_utils",
        # Implicit absl.testing.absltest dependency.
        # Implicit absl.testing.parameterized dependency.
        # Implicit upb python proto dependency.
        # Implicit jax dependency.
        # Implicit numpy dependency.
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis/layers:multi_query_attention",
    ],
)

py_library(
    name = "embedding_softmax",
    srcs = ["embedding_softmax.py"],
    type_checking = True,
    deps = [
        ":linears",
        ":operations",
        ":quantization_hparams",
        ":quantizer",
        ":utils",
        # Implicit jax dependency.
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis:py_utils",
        "//praxis:pytypes",
        "//praxis/layers:activations",
        "//praxis/layers:embedding_softmax",
        "//praxis/layers:linears",
    ],
)

py_test(
    name = "embedding_softmax_test",
    srcs = ["embedding_softmax_test.py"],
    type_checking = True,
    deps = [
        ":layers",
        ":quantization_hparams",
        ":utils",
        # Implicit absl.testing.absltest dependency.
        # Implicit absl.testing.parameterized dependency.
        # Implicit upb python proto dependency.
        # Implicit jax dependency.
        # Implicit numpy dependency.
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis:test_utils",
        "//praxis/layers:embedding_softmax",
    ],
)

py_library(
    name = "ngrammer",
    srcs = ["ngrammer.py"],
    type_checking = True,
    deps = [
        ":embedding_softmax",
        ":quantization_hparams",
        # Implicit jax dependency.
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis/layers:ngrammer",
        "//praxis/layers:normalizations",
    ],
)

py_test(
    name = "ngrammer_test",
    srcs = ["ngrammer_test.py"],
    type_checking = True,
    deps = [
        ":layers",
        ":quantization_hparams",
        # Implicit absl.testing.absltest dependency.
        # Implicit absl.testing.parameterized dependency.
        # Implicit upb python proto dependency.
        # Implicit jax dependency.
        # Implicit numpy dependency.
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis:test_utils",
        "//praxis/layers:embedding_softmax",
        "//praxis/layers:ngrammer",
    ],
)

py_library(
    name = "operations",
    srcs = ["operations.py"],
    type_checking = True,
    deps = [
        ":optimization",
        ":quantization_hparams",
        ":utils",
        # Implicit absl.logging dependency.
        # Implicit jax dependency.
        # Implicit numpy dependency.
        # Implicit opt_einsum dependency from jax.
        "//praxis:pytypes",
    ],
)

py_test(
    name = "operations_test",
    srcs = ["operations_test.py"],
    type_checking = True,
    deps = [
        ":operations",
        ":quantization_hparams",
        ":quantizer",
        ":utils",
        # Implicit absl.testing.absltest dependency.
        # Implicit absl.testing.parameterized dependency.
        # Implicit upb python proto dependency.
        # Implicit jax dependency.
        # Implicit numpy dependency.
        # Implicit opt_einsum dependency from jax.
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis:test_utils",
    ],
)

py_test(
    name = "quantization_test",
    srcs = ["quantization_test.py"],
    type_checking = True,
    deps = [
        ":linears",
        ":operations",
        ":quantization_hparams",
        # Implicit absl.testing.absltest dependency.
        # Implicit upb python proto dependency.
        # Implicit jax dependency.
        # Implicit numpy dependency.
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis:test_utils",
        "//praxis/layers:repeats",
    ],
)

py_library(
    name = "optimization",
    srcs = ["optimization.py"],
    type_checking = True,
    deps = [
        # Implicit jax dependency.
        # Implicit numpy dependency.
        "//praxis:pytypes",
    ],
)

py_test(
    name = "optimization_test",
    srcs = ["optimization_test.py"],
    type_checking = True,
    deps = [
        ":optimization",
        # Implicit absl.testing.absltest dependency.
        # Implicit upb python proto dependency.
        # Implicit jax dependency.
        # Implicit numpy dependency.
        "//praxis:test_utils",
    ],
)

py_library(
    name = "quantizer",
    srcs = ["quantizer.py"],
    type_checking = True,
    deps = [
        ":operations",
        ":quantization_hparams",
        ":utils",
        # Internal dependency for internal quantization support.
        # Implicit absl.logging dependency.
        # Implicit flax.core dependency.
        # Implicit jax dependency.
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis:py_utils",
        "//praxis:pytypes",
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
        "//praxis:pytypes",
        "//praxis:test_utils",
    ],
)

py_library(
    name = "quantization_hparams",
    srcs = ["quantization_hparams.py"],
    type_checking = True,
    deps = [
        # Internal dependency for internal quantization hyper parameters.
        # Implicit jax dependency.
        "//praxis:base_layer",
    ],
)

py_library(
    name = "utils",
    srcs = ["utils.py"],
    type_checking = True,
    deps = [
        # Implicit fiddle dependency.
        # Implicit jax dependency.
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
    ],
)

py_library(
    name = "automl_select",
    srcs = ["automl_select.py"],
    type_checking = True,
    deps = [
        # Implicit flax.core dependency.
        # Implicit jax dependency.
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis:pytypes",
    ],
)

py_library(
    name = "searchable",
    srcs = ["searchable.py"],
    type_checking = True,
    deps = [
        ":attentions",
        ":automl_select",
        ":linears",
        ":quantization_hparams",
        ":quantizer",
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
    ],
)

py_library(
    name = "overflow_check",
    srcs = ["overflow_check.py"],
    type_checking = True,
    deps = [
        # Implicit absl.logging dependency.
        # Implicit jax dependency.
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis:pytypes",
        "//praxis/layers:attentions",
        "//praxis/layers:linears",
        "//praxis/layers:multi_query_attention",
    ],
)

py_test(
    name = "overflow_check_test",
    srcs = ["overflow_check_test.py"],
    type_checking = True,
    deps = [
        ":layers",
        ":overflow_check",
        # Implicit absl.testing.absltest dependency.
        # Implicit absl.testing.parameterized dependency.
        # Implicit upb python proto dependency.
        # Implicit jax dependency.
        # Implicit numpy dependency.
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis:test_utils",
        "//praxis/layers",
        "//praxis/layers:multi_query_attention",
    ],
)

py_test(
    name = "utils_test",
    srcs = ["utils_test.py"],
    type_checking = True,
    deps = [
        ":utils",
        # Implicit absl.testing.absltest dependency.
        # Implicit absl.testing.parameterized dependency.
        # Implicit upb python proto dependency.
        # Implicit jax dependency.
        # Implicit numpy dependency.
        "//praxis:pax_fiddle",
        "//praxis:test_utils",
    ],
)

py_test(
    name = "automl_select_test",
    srcs = ["automl_select_test.py"],
    type_checking = True,
    deps = [
        ":automl_select",
        ":quantization_hparams",
        ":quantizer",
        # Implicit absl.testing.absltest dependency.
        # Implicit upb python proto dependency.
        # Implicit jax dependency.
        "//praxis:base_hyperparams",
        "//praxis:pax_fiddle",
        "//praxis:test_utils",
    ],
)

py_test(
    name = "searchable_test",
    srcs = ["searchable_test.py"],
    type_checking = True,
    deps = [
        ":quantization_hparams",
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
