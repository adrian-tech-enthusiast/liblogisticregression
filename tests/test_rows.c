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
 * @file test_rows.c
 * @brief What several groups of tests share: settings, random rows, and a fit with a model of its
 * own.
 */

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <num.h>
#include <prng.h>
#include "../include/logistic_regression.h"
#include "test_rows.h"

/** {@inheritdoc} */
struct logistic_regression_settings make_settings(enum logistic_regression_kind kind, size_t weight_count, size_t items_per_row, double penalty) {
  return (struct logistic_regression_settings){
    .kind = kind,
    .weight_count = weight_count,
    .items_per_row = items_per_row,
    .unpenalized_count = (penalty == 0.0) ? weight_count : 0,
    .penalty = penalty,
    .step_limit = LOGISTIC_REGRESSION_USUAL_STEP_LIMIT,
    .tolerance = LOGISTIC_REGRESSION_USUAL_TOLERANCE,
  };
}

/** {@inheritdoc} */
struct logistic_regression_rows write_random_rows(const struct logistic_regression_settings *settings, uint64_t seed, size_t row_count, struct test_rows *room) {
  struct prng generator = prng_start(seed);
  size_t item_count = row_count * settings->items_per_row;
  for (size_t i = 0; i < item_count * settings->weight_count; i++) {
    double number = prng_next_double(&generator);
    room->items[i] = (4.0 * number) - 2.0;
  }
  num_clear(room->labels, item_count);
  for (size_t row = 0; row < row_count; row++) {
    bool is_choice = (settings->kind == LOGISTIC_REGRESSION_ONE_OF_SEVERAL);
    uint64_t chosen = prng_next_below(&generator, is_choice ? settings->items_per_row : 2);
    if (is_choice) {
      room->labels[(row * settings->items_per_row) + chosen] = 1.0;
    } else {
      room->labels[row] = (double)chosen;
    }
  }
  return (struct logistic_regression_rows){.items = room->items, .labels = room->labels, .row_count = row_count};
}

/** {@inheritdoc} */
enum logistic_regression_status fit_new_model(const struct logistic_regression_settings *settings, const struct logistic_regression_rows *rows, double *weights_out, struct logistic_regression_report *report_out) {
  struct logistic_regression *model = NULL;
  enum logistic_regression_status status = logistic_regression_create(settings, &model);
  if (status != LOGISTIC_REGRESSION_OK) {
    num_fill((double)NAN, weights_out, settings->weight_count);
    return status;
  }
  status = logistic_regression_fit(model, rows, report_out);
  enum logistic_regression_status copied = logistic_regression_copy_weights(model, weights_out);
  logistic_regression_destroy(&model);
  return (status == LOGISTIC_REGRESSION_OK) ? copied : status;
}

/** {@inheritdoc} */
size_t count_numbers(const double *values, size_t count) {
  size_t number_count = 0;
  for (size_t i = 0; i < count; i++) {
    if (!isnan(values[i])) {
      number_count++;
    }
  }
  return number_count;
}
