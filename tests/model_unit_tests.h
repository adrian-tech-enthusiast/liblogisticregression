/*
  +----------------------------------------------------------------------+
  | Copyright 2026 Adrián Morelos                                        |
  +----------------------------------------------------------------------+
  | This source file is subject to the Apache License 2.0 that is        |
  | bundled with this package in the file LICENSE, and is available      |
  | through the World Wide Web at                                        |
  | <https://www.apache.org/licenses/LICENSE-2.0>.                       |
  |                                                                      |
  | SPDX-License-Identifier: Apache-2.0                                  |
  +----------------------------------------------------------------------+
  | Author: Adrián Morelos <https://github.com/adrian-tech-enthusiast>   |
  +----------------------------------------------------------------------+
*/

/**
 * @file model_unit_tests.h
 * @brief The tests of a model and its weights.
 */

#ifndef MODEL_UNIT_TESTS_H
#define MODEL_UNIT_TESTS_H

#include <stddef.h>

/**
 * Run the group.
 *
 * @return size_t
 *   How many checks failed.
 */
size_t run_model_unit_tests(void);

#endif // MODEL_UNIT_TESTS_H
