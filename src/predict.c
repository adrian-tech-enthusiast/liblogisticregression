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
 * @file predict.c
 * @brief Give the probabilities of one row.
 */

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <activation.h>
#include <matrixmath_rows.h>
#include <num.h>
#include "../include/logistic_regression.h"
#include "model.h"

/**
 * Write NaN in the place of each probability, and give the reason.
 *
 * @param const struct logistic_regression *model
 *   The model.
 * @param enum logistic_regression_status status
 *   The reason.
 * @param double *probabilities_out
 *   Receives items_per_row times NaN.
 *
 * @return enum logistic_regression_status
 *   The same reason.
 */
static enum logistic_regression_status refuse(const struct logistic_regression *model, enum logistic_regression_status status, double *probabilities_out) {
  num_fill((double)NAN, probabilities_out, model->settings.items_per_row);
  return status;
}

/** {@inheritdoc} */
enum logistic_regression_status logistic_regression_predict(const struct logistic_regression *model, const double *items, double *probabilities_out) {
  if (model == NULL || items == NULL || probabilities_out == NULL) {
    return LOGISTIC_REGRESSION_BAD_ARGUMENT;
  }
  if (!model->has_weights) {
    return refuse(model, LOGISTIC_REGRESSION_NO_WEIGHTS, probabilities_out);
  }
  size_t item_count = model->settings.items_per_row;
  const struct matrix_rows row = {.values = items, .row_count = item_count, .column_count = model->settings.weight_count};
  if (matrix_rows_multiply_vector_into(&row, model->weights, probabilities_out) != MATRIX_OK) {
    return LOGISTIC_REGRESSION_BAD_ARGUMENT;
  }

  // A score of minus infinity has a sigmoid and a softmax, and is still no score.
  bool has_scores = num_are_finite(probabilities_out, item_count);
  enum activation_status status = ACTIVATION_OK;
  if (model->settings.kind == LOGISTIC_REGRESSION_YES_OR_NO) {
    probabilities_out[0] = activation_sigmoid(probabilities_out[0]);
  } else {
    status = activation_softmax(probabilities_out, probabilities_out, item_count);
  }
  if (status != ACTIVATION_OK || !has_scores) {
    return refuse(model, LOGISTIC_REGRESSION_OUT_OF_RANGE, probabilities_out);
  }
  return LOGISTIC_REGRESSION_OK;
}
