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
 * @file model.c
 * @brief Create and free a model, and give it its weights.
 */

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <allocator.h>
#include <allocator_arrays.h>
#include <matrixmath.h>
#include <num.h>
#include "../include/logistic_regression.h"
#include "model.h"

/**
 * How many rows of one item go through the sums together. More of them are no faster.
 */
#define ROWS_PER_BLOCK 32

/**
 * How many arrays a model has, next to its vectors and matrices.
 */
#define ARRAY_COUNT 7

/**
 * List the arrays of a model, so that they are created and freed by the same list.
 *
 * @param struct logistic_regression *model
 *   The model, with its settings and its block size.
 * @param struct allocator_array arrays_out[static ARRAY_COUNT]
 *   Receives the list.
 */
static void list_arrays(struct logistic_regression *model, struct allocator_array arrays_out[static ARRAY_COUNT]) {
  size_t weight_count = model->settings.weight_count;
  arrays_out[0] = (struct allocator_array){.doubles = &model->weights, .count = weight_count};
  arrays_out[1] = (struct allocator_array){.doubles = &model->candidate, .count = weight_count};
  arrays_out[2] = (struct allocator_array){.doubles = &model->mean_item, .count = weight_count};
  arrays_out[3] = (struct allocator_array){.doubles = &model->mean_squares, .count = weight_count};
  arrays_out[4] = (struct allocator_array){.doubles = &model->scores, .count = model->block_size};
  arrays_out[5] = (struct allocator_array){.doubles = &model->residuals, .count = model->block_size};
  arrays_out[6] = (struct allocator_array){.doubles = &model->curvatures, .count = model->block_size};
}

/**
 * Create everything that a model holds.
 *
 * @param struct logistic_regression *model
 *   The model, with its settings and its block size. logistic_regression_destroy() frees the parts
 *   that are there, also after a failure.
 *
 * @return bool
 *   True when every part is there, and false when there is not enough memory.
 */
static bool create_parts(struct logistic_regression *model) {
  size_t weight_count = model->settings.weight_count;
  struct allocator_array arrays[ARRAY_COUNT];
  list_arrays(model, arrays);
  enum allocator_status status = allocator_create_arrays(arrays, ARRAY_COUNT);
  if (status != ALLOCATOR_OK) {
    return false;
  }
  model->gradient = vector_create(weight_count);
  model->step = vector_create(weight_count);
  model->hessian = matrix_create(weight_count, weight_count);
  model->factor = matrix_create(weight_count, weight_count);
  bool has_vectors = (model->gradient != NULL && model->step != NULL);
  return has_vectors && model->hessian != NULL && model->factor != NULL;
}

/** {@inheritdoc} */
enum logistic_regression_status logistic_regression_create(const struct logistic_regression_settings *settings, struct logistic_regression **model_out) {
  if (model_out == NULL) {
    return LOGISTIC_REGRESSION_BAD_ARGUMENT;
  }
  *model_out = NULL;
  enum logistic_regression_status status = logistic_regression_check_settings(settings);
  if (status != LOGISTIC_REGRESSION_OK) {
    return status;
  }
  struct logistic_regression *model = allocator_allocate_zeroed(1, sizeof(*model));
  if (model == NULL) {
    return LOGISTIC_REGRESSION_NO_MEMORY;
  }
  model->settings = *settings;
  model->block_size = (settings->kind == LOGISTIC_REGRESSION_YES_OR_NO) ? ROWS_PER_BLOCK : settings->items_per_row;
  if (!create_parts(model)) {
    logistic_regression_destroy(&model);
    return LOGISTIC_REGRESSION_NO_MEMORY;
  }
  num_fill((double)NAN, model->weights, settings->weight_count);
  *model_out = model;
  return LOGISTIC_REGRESSION_OK;
}

/** {@inheritdoc} */
void logistic_regression_destroy(struct logistic_regression **model) {
  if (model == NULL || *model == NULL) {
    return;
  }
  struct allocator_array arrays[ARRAY_COUNT];
  list_arrays(*model, arrays);
  allocator_free_arrays(arrays, ARRAY_COUNT);
  vector_destroy(&(*model)->gradient);
  vector_destroy(&(*model)->step);
  matrix_destroy(&(*model)->hessian);
  matrix_destroy(&(*model)->factor);
  allocator_free(*model);
  *model = NULL;
}

/** {@inheritdoc} */
enum logistic_regression_status logistic_regression_copy_weights(const struct logistic_regression *model, double *weights_out) {
  if (model == NULL || weights_out == NULL) {
    return LOGISTIC_REGRESSION_BAD_ARGUMENT;
  }
  num_copy(model->weights, weights_out, model->settings.weight_count);
  return model->has_weights ? LOGISTIC_REGRESSION_OK : LOGISTIC_REGRESSION_NO_WEIGHTS;
}

/** {@inheritdoc} */
enum logistic_regression_status logistic_regression_set_weights(struct logistic_regression *model, const double *weights) {
  if (model == NULL || weights == NULL) {
    return LOGISTIC_REGRESSION_BAD_ARGUMENT;
  }
  if (!num_are_finite(weights, model->settings.weight_count)) {
    return LOGISTIC_REGRESSION_NOT_FINITE;
  }
  num_copy(weights, model->weights, model->settings.weight_count);
  model->has_weights = true;
  return LOGISTIC_REGRESSION_OK;
}
