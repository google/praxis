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
#   Sparsity related layers. The public API is defined in __init__.py.

load("//praxis:build-visibility.bzl", "JAX_VISIBILITY")
load("//third_party/bazel_rules/rules_python/python:py_library.bzl", "py_library")
load("//third_party/bazel_rules/rules_python/python:py_test.bzl", "py_test")

package(default_visibility = JAX_VISIBILITY)

py_library(
    name = "layers",
    srcs = ["__init__.py"],
    type_checking = True,
)

py_library(
    name = "sparsity_hparams",
    srcs = ["sparsity_hparams.py"],
    type_checking = True,
    deps = [":sparsity_modes"],
)

py_library(
    name = "sparsity",
    srcs = ["sparsity.py"],
    type_checking = True,
    deps = [
        ":sparsity_hparams",
        # Implicit jax dependency.
    ],
)

py_test(
    name = "sparsity_test",
    srcs = ["sparsity_test.py"],
    type_checking = True,
    deps = [
        ":sparsity",
        ":sparsity_hparams",
        # Implicit absl.testing.absltest dependency.
        # Implicit absl.testing.parameterized dependency.
        # Implicit upb python proto dependency.
        # Implicit jax dependency.
        # Implicit numpy dependency.
    ],
)

py_library(
    name = "sparsity_modes",
    srcs = ["sparsity_modes.py"],
    type_checking = True,
    deps = [
        # Implicit jax dependency.
        "//praxis:pytypes",
    ],
)

py_test(
    name = "linears_test",
    srcs = ["linears_test.py"],
    type_checking = True,
    deps = [
        ":sparsity_hparams",
        ":sparsity_modes",
        # Implicit absl.logging dependency.
        # Implicit absl.testing.absltest dependency.
        # Implicit absl.testing.parameterized dependency.
        # Implicit upb python proto dependency.
        # Implicit jax dependency.
        # Implicit numpy dependency.
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis:test_utils",
        "//praxis/layers:linears",
        "//praxis/layers/quantization:linears",
    ],
)

py_test(
    name = "attentions_test",
    srcs = ["attentions_test.py"],
    type_checking = True,
    deps = [
        ":sparsity_hparams",
        ":sparsity_modes",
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
        "//praxis/layers/quantization:attentions",
    ],
)

py_library(
    name = "sparsifier",
    srcs = ["sparsifier.py"],
    type_checking = True,
    deps = [
        ":sparsity",
        ":sparsity_hparams",
        ":sparsity_modes",
        # Implicit jax dependency.
        "//praxis:base_layer",
        "//praxis:pytypes",
    ],
)

py_test(
    name = "sparsifier_test",
    srcs = ["sparsifier_test.py"],
    type_checking = True,
    deps = [
        ":sparsifier",
        ":sparsity_hparams",
        ":sparsity_modes",
        # Implicit absl.testing.absltest dependency.
        # Implicit absl.testing.parameterized dependency.
        # Implicit upb python proto dependency.
        # Implicit jax dependency.
        # Implicit numpy dependency.
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis:test_utils",
        "//praxis/layers:linears",
        "//praxis/layers/quantization:layers",
    ],
)
