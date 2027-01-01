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
 * @file settings.c
 * @brief Tell whether a model can have its settings.
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <allocator_size.h>
#include <num.h>
#include "../include/logistic_regression.h"

/**
 * Tell whether the kind, the number of weights and the number of items fit together.
 *
 * @param const struct logistic_regression_settings *settings
 *   The settings.
 *
 * @return bool
 *   True when they do.
 */
static bool has_shape(const struct logistic_regression_settings *settings) {
  if (settings->weight_count == 0 || settings->items_per_row == 0) {
    return false;
  }
  if (settings->kind == LOGISTIC_REGRESSION_YES_OR_NO) {
    return settings->items_per_row == 1;
  }
  return settings->kind == LOGISTIC_REGRESSION_ONE_OF_SEVERAL;
}

/**
 * Tell whether the penalty fits to the number of weights that have none. A penalty that no weight
 * gets is a mistake, and so is a penalty of 0 for a weight that should have one.
 *
 * @param const struct logistic_regression_settings *settings
 *   The settings.
 *
 * @return bool
 *   True when it does.
 */
static bool has_right_penalty(const struct logistic_regression_settings *settings) {
  if (settings->unpenalized_count > settings->weight_count) {
    return false;
  }
  if (settings->unpenalized_count == settings->weight_count) {
    return settings->penalty == 0.0;
  }
  return num_is_finite_positive(settings->penalty);
}

/**
 * Tell whether the arrays of a model, and one row of items, are small enough to have a size.
 *
 * @param const struct logistic_regression_settings *settings
 *   The settings.
 *
 * @return bool
 *   True when they are.
 */
static bool can_have_size(const struct logistic_regression_settings *settings) {
  size_t hessian_count = allocator_size_multiply(settings->weight_count, settings->weight_count);
  size_t row_count = allocator_size_multiply(settings->weight_count, settings->items_per_row);
  size_t largest_count = SIZE_MAX / sizeof(double);
  return hessian_count <= largest_count && row_count <= largest_count;
}

/** {@inheritdoc} */
enum logistic_regression_status logistic_regression_check_settings(const struct logistic_regression_settings *settings) {
  if (settings == NULL || !has_shape(settings) || !has_right_penalty(settings)) {
    return LOGISTIC_REGRESSION_BAD_ARGUMENT;
  }
  if (settings->step_limit == 0 || !num_is_finite_positive(settings->tolerance)) {
    return LOGISTIC_REGRESSION_BAD_ARGUMENT;
  }
  return can_have_size(settings) ? LOGISTIC_REGRESSION_OK : LOGISTIC_REGRESSION_TOO_LARGE;
}
