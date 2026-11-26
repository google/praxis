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

load("//praxis:build-visibility.bzl", "JAX_VISIBILITY")
load("//third_party/bazel_rules/rules_python/python:py_library.bzl", "py_library")

# Description:
#   video related layers. The public API is defined in __init__.py.
load("//third_party/bazel_rules/rules_python/python:py_test.bzl", "py_test")

package(default_visibility = JAX_VISIBILITY)

py_library(
    name = "enc_dec_3dcnn",
    srcs = [
        "enc_dec_3dcnn.py",
    ],
    type_checking = True,
    deps = [
        # Implicit jax dependency.
        # Implicit numpy dependency.
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis:py_utils",
        "//praxis:pytypes",
        "//praxis/layers:activations",
        "//praxis/layers:convolutions",
        "//praxis/layers:linears",
        "//praxis/layers:normalizations",
    ],
)

py_test(
    name = "enc_dec_3dcnn_test",
    srcs = [
        "enc_dec_3dcnn_test.py",
    ],
    type_checking = True,
    deps = [
        ":enc_dec_3dcnn",
        # Implicit absl.logging dependency.
        # Implicit absl.testing.absltest dependency.
        # Implicit jax dependency.
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis:test_utils",
    ],
)

py_library(
    name = "losses",
    srcs = [
        "losses.py",
    ],
    type_checking = True,
    deps = [
        # Implicit jax dependency.
        "//praxis:base_layer",
        "//praxis:base_model",
        "//praxis:py_utils",
        "//praxis:pytypes",
    ],
)

py_test(
    name = "losses_test",
    srcs = [
        "losses_test.py",
    ],
    type_checking = True,
    deps = [
        ":losses",
        ":vqvae",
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
    name = "quantizer",
    srcs = [
        "quantizer.py",
    ],
    type_checking = True,
    deps = [
        # Implicit jax dependency.
        # Implicit numpy dependency.
        "//praxis:base_layer",
        "//praxis:py_utils",
        "//praxis:pytypes",
    ],
)

py_test(
    name = "quantizer_test",
    srcs = [
        "quantizer_test.py",
    ],
    type_checking = True,
    deps = [
        ":quantizer",
        # Implicit absl.testing.absltest dependency.
        # Implicit absl.testing.parameterized dependency.
        # Implicit jax dependency.
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis:py_utils",
        "//praxis:test_utils",
    ],
)

py_library(
    name = "vqvae",
    srcs = [
        "vqvae.py",
    ],
    type_checking = True,
    deps = [
        ":enc_dec_3dcnn",
        ":quantizer",
        # Implicit jax dependency.
        "//praxis:base_layer",
        "//praxis:base_model",
        "//praxis:pax_fiddle",
        "//praxis:py_utils",
        "//praxis:pytypes",
        "//praxis/layers:activations",
        "//praxis/layers:convolutions",
        "//praxis/layers:linears",
    ],
)

py_test(
    name = "vqvae_test",
    srcs = [
        "vqvae_test.py",
    ],
    type_checking = True,
    deps = [
        ":quantizer",
        ":vqvae",
        # Implicit absl.testing.absltest dependency.
        # Implicit absl.testing.parameterized dependency.
        # Implicit jax dependency.
        "//praxis:base_layer",
        "//praxis:pax_fiddle",
        "//praxis:py_utils",
        "//praxis:test_utils",
    ],
)
