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
 * @file rows.c
 * @brief Tell whether a model can learn from the rows of a program.
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <allocator_size.h>
#include <num.h>
#include "../include/logistic_regression.h"
#include "model.h"
#include "rows.h"

/**
 * Look at the labels of one row.
 *
 * @param const struct logistic_regression_settings *settings
 *   The settings of the model.
 * @param const double *labels
 *   The labels, one for each item of the row.
 *
 * @return enum logistic_regression_status
 *   LOGISTIC_REGRESSION_OK, LOGISTIC_REGRESSION_BAD_LABEL, or LOGISTIC_REGRESSION_NO_SINGLE_CHOICE.
 */
static enum logistic_regression_status check_labels(const struct logistic_regression_settings *settings, const double *labels) {
  size_t chosen_count = 0;
  for (size_t i = 0; i < settings->items_per_row; i++) {
    if (labels[i] != 0.0 && labels[i] != 1.0) {
      return LOGISTIC_REGRESSION_BAD_LABEL;
    }
    if (labels[i] == 1.0) {
      chosen_count++;
    }
  }
  if (settings->kind == LOGISTIC_REGRESSION_ONE_OF_SEVERAL && chosen_count != 1) {
    return LOGISTIC_REGRESSION_NO_SINGLE_CHOICE;
  }
  return LOGISTIC_REGRESSION_OK;
}

/**
 * Tell whether there are rows at all.
 *
 * @param const struct logistic_regression_rows *rows
 *   The rows.
 *
 * @return bool
 *   False when the items or the labels are missing, or when there is no row.
 */
static bool are_there(const struct logistic_regression_rows *rows) {
  return rows->items != NULL && rows->labels != NULL && rows->row_count > 0;
}

/** {@inheritdoc} */
enum logistic_regression_status logistic_regression_internal_check_rows(const struct logistic_regression *model, const struct logistic_regression_rows *rows, size_t *wrong_row_out) {
  *wrong_row_out = SIZE_MAX;
  if (rows == NULL || !are_there(rows)) {
    return LOGISTIC_REGRESSION_BAD_ARGUMENT;
  }
  const struct logistic_regression_settings *settings = &model->settings;
  size_t row_size = settings->items_per_row * settings->weight_count;
  size_t value_count = allocator_size_multiply(rows->row_count, row_size);
  if (!allocator_is_possible(value_count, sizeof(*rows->items))) {
    return LOGISTIC_REGRESSION_TOO_LARGE;
  }
  for (size_t row = 0; row < rows->row_count; row++) {
    enum logistic_regression_status status = check_labels(settings, &rows->labels[row * settings->items_per_row]);
    if (status == LOGISTIC_REGRESSION_OK && !num_are_finite(&rows->items[row * row_size], row_size)) {
      status = LOGISTIC_REGRESSION_NOT_FINITE;
    }
    if (status != LOGISTIC_REGRESSION_OK) {
      *wrong_row_out = row;
      return status;
    }
  }
  return LOGISTIC_REGRESSION_OK;
}
