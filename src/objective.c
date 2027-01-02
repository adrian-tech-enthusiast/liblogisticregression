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
 * @file objective.c
 * @brief What a fit makes small, the mean loss of the rows plus the penalty, and its derivatives.
 */

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <activation.h>
#include <allocator_overlap.h>
#include <allocator_size.h>
#include <loss.h>
#include <matrixmath_rows.h>
#include <num.h>
#include "../include/logistic_regression.h"
#include "model.h"
#include "objective.h"
#include "rows.h"

/**
 * Find the items that go through the sums together.
 *
 * @param const struct logistic_regression *model
 *   The model.
 * @param const struct logistic_regression_rows *rows
 *   The rows.
 * @param size_t first
 *   The first of these items, counted from the first one of all rows.
 *
 * @return struct matrix_rows
 *   The items of one row, or those of a few rows with one item each. Each item is a row of numbers
 *   for libmatrixmath.
 */
static struct matrix_rows find_block(const struct logistic_regression *model, const struct logistic_regression_rows *rows, size_t first) {
  size_t weight_count = model->settings.weight_count;
  size_t item_count = rows->row_count * model->settings.items_per_row;
  size_t block_count = num_smaller_size(model->block_size, item_count - first);
  return (struct matrix_rows){.values = &rows->items[first * weight_count], .row_count = block_count, .column_count = weight_count};
}

/**
 * Calculate the scores of a block of items.
 *
 * @param struct logistic_regression *model
 *   The model, which receives the scores.
 * @param const struct matrix_rows *block
 *   The items.
 * @param const double *weights
 *   The weights.
 */
static void score_block(struct logistic_regression *model, const struct matrix_rows *block, const double *weights) {
  (void)matrix_rows_multiply_vector_into(block, weights, model->scores); // It refuses only arrays that share memory, and the model's are its own.
}

/**
 * Add a block of items to the gradient and to the Hessian.
 *
 * @param struct logistic_regression *model
 *   The model, with the residuals of the items.
 * @param const struct matrix_rows *block
 *   The items.
 */
static void add_block(struct logistic_regression *model, const struct matrix_rows *block) {
  (void)matrix_rows_add_multiples(block, model->residuals, model->gradient->items); // It refuses only arrays that share memory, and the model's are its own.
  (void)matrix_rows_add_squares(block, model->curvatures, model->hessian->items); // The same.
}

/**
 * Calculate the loss of one row with several items.
 *
 * @param const struct logistic_regression *model
 *   The model, with the scores of the row.
 * @param const double *labels
 *   The labels of the row. One of them is 1.
 *
 * @return double
 *   The loss, or NaN when the scores have no answer.
 */
static double calculate_choice_loss(const struct logistic_regression *model, const double *labels) {
  size_t chosen = 0;
  while (labels[chosen] != 1.0) {
    chosen++;
  }
  double loss;
  enum loss_status status = loss_softmax_cross_entropy(chosen, model->scores, model->settings.items_per_row, &loss);
  return (status == LOSS_OK) ? loss : (double)NAN;
}

/**
 * Add up the losses of all rows, without the penalty.
 *
 * @param struct logistic_regression *model
 *   The model.
 * @param const struct logistic_regression_rows *rows
 *   The rows.
 * @param const double *weights
 *   The weights.
 *
 * @return double
 *   The sum.
 */
static double sum_losses(struct logistic_regression *model, const struct logistic_regression_rows *rows, const double *weights) {
  size_t item_count = rows->row_count * model->settings.items_per_row;
  double sum = 0.0;
  for (size_t first = 0; first < item_count; first += model->block_size) {
    const struct matrix_rows block = find_block(model, rows, first);
    const double *labels = &rows->labels[first];
    score_block(model, &block, weights);
    if (model->settings.kind == LOGISTIC_REGRESSION_ONE_OF_SEVERAL) {
      sum += calculate_choice_loss(model, labels);
      continue;
    }
    for (size_t i = 0; i < block.row_count; i++) {
      sum += loss_binary_cross_entropy(model->scores[i], labels[i]);
    }
  }
  return sum;
}

/** {@inheritdoc} */
double logistic_regression_internal_calculate_loss(struct logistic_regression *model, const struct logistic_regression_rows *rows, const double *weights) {
  const struct logistic_regression_settings *settings = &model->settings;
  double mean_loss = sum_losses(model, rows, weights) / (double)rows->row_count;
  const double *penalized = &weights[settings->unpenalized_count];
  double squared_length = num_dot_product(penalized, penalized, settings->weight_count - settings->unpenalized_count);
  return mean_loss + ((settings->penalty / 2.0) * squared_length);
}

/**
 * Add a block of rows with one item each to the gradient and to the Hessian.
 *
 * @param struct logistic_regression *model
 *   The model, with the scores of the block.
 * @param const struct matrix_rows *block
 *   The block.
 * @param const double *labels
 *   The labels of its items.
 */
static void add_yes_or_no_rows(struct logistic_regression *model, const struct matrix_rows *block, const double *labels) {
  for (size_t i = 0; i < block->row_count; i++) {
    double probability = activation_sigmoid(model->scores[i]);
    model->residuals[i] = probability - labels[i];
    model->curvatures[i] = activation_sigmoid_derivative_from_output(probability);
  }
  add_block(model, block);
}

/**
 * Add a row with several items to the gradient and to the Hessian. Its part of the Hessian is the
 * covariance of the items under their probabilities: the mean of the squares less the square of the
 * mean.
 *
 * @param struct logistic_regression *model
 *   The model, with the scores of the row.
 * @param const struct matrix_rows *row
 *   The row.
 * @param const double *labels
 *   The labels of its items.
 *
 * @return enum activation_status
 *   ACTIVATION_OK, or why the scores give no probabilities. Nothing is added then.
 */
static enum activation_status add_choice(struct logistic_regression *model, const struct matrix_rows *row, const double *labels) {
  double *probabilities = model->curvatures;
  enum activation_status status = activation_softmax(model->scores, probabilities, row->row_count);
  if (status != ACTIVATION_OK) {
    return status;
  }
  num_subtract(probabilities, labels, model->residuals, row->row_count);
  add_block(model, row);

  double minus_one = -1.0;
  const struct matrix_rows mean = {.values = model->mean_item, .row_count = 1, .column_count = row->column_count};
  num_clear(model->mean_item, row->column_count);
  (void)matrix_rows_add_multiples(row, probabilities, model->mean_item); // As in add_block().
  (void)matrix_rows_add_squares(&mean, &minus_one, model->hessian->items); // The same.
  for (size_t i = 0; i < row->column_count; i++) {
    model->mean_squares[i] += model->mean_item[i] * model->mean_item[i];
  }
  return ACTIVATION_OK;
}

/**
 * Add up the derivatives of all rows, without the penalty.
 *
 * @param struct logistic_regression *model
 *   The model.
 * @param const struct logistic_regression_rows *rows
 *   The rows.
 *
 * @return enum activation_status
 *   ACTIVATION_OK, or why the scores of a row give no probabilities.
 */
static enum activation_status sum_derivatives(struct logistic_regression *model, const struct logistic_regression_rows *rows) {
  size_t item_count = rows->row_count * model->settings.items_per_row;
  for (size_t first = 0; first < item_count; first += model->block_size) {
    const struct matrix_rows block = find_block(model, rows, first);
    const double *labels = &rows->labels[first];
    score_block(model, &block, model->weights);
    if (model->settings.kind == LOGISTIC_REGRESSION_YES_OR_NO) {
      add_yes_or_no_rows(model, &block, labels);
      continue;
    }
    enum activation_status status = add_choice(model, &block, labels);
    if (status != ACTIVATION_OK) {
      return status;
    }
  }
  return ACTIVATION_OK;
}

/** {@inheritdoc} */
enum logistic_regression_status logistic_regression_internal_calculate_derivatives(struct logistic_regression *model, const struct logistic_regression_rows *rows) {
  const struct logistic_regression_settings *settings = &model->settings;
  size_t weight_count = settings->weight_count;
  double *gradient = model->gradient->items;
  double *hessian = model->hessian->items;
  num_clear(gradient, weight_count);
  num_clear(model->mean_squares, weight_count);
  num_clear(hessian, weight_count * weight_count);
  enum activation_status status = sum_derivatives(model, rows);
  if (status != ACTIVATION_OK) {
    return LOGISTIC_REGRESSION_OUT_OF_RANGE;
  }

  double row_part = 1.0 / (double)rows->row_count;
  num_scale(row_part, gradient, gradient, weight_count);
  num_scale(row_part, model->mean_squares, model->mean_squares, weight_count);
  num_scale(row_part, hessian, hessian, weight_count * weight_count);
  for (size_t i = settings->unpenalized_count; i < weight_count; i++) {
    gradient[i] += settings->penalty * model->weights[i];
    hessian[(i * weight_count) + i] += settings->penalty;
  }
  return num_are_finite(gradient, weight_count) ? LOGISTIC_REGRESSION_OK : LOGISTIC_REGRESSION_OUT_OF_RANGE;
}

/**
 * Tell whether the loss and the gradient of the model's own weights can be calculated.
 *
 * @param const struct logistic_regression *model
 *   The model.
 * @param const struct logistic_regression_rows *rows
 *   The rows of the program.
 *
 * @return enum logistic_regression_status
 *   LOGISTIC_REGRESSION_OK, LOGISTIC_REGRESSION_NO_WEIGHTS, or what is wrong with the rows.
 */
static enum logistic_regression_status check_question(const struct logistic_regression *model, const struct logistic_regression_rows *rows) {
  size_t wrong_row;
  enum logistic_regression_status status = logistic_regression_internal_check_rows(model, rows, &wrong_row);
  if (status != LOGISTIC_REGRESSION_OK) {
    return status;
  }
  return model->has_weights ? LOGISTIC_REGRESSION_OK : LOGISTIC_REGRESSION_NO_WEIGHTS;
}

/**
 * Tell whether the place for a gradient shares no memory with the rows.
 *
 * @param const struct logistic_regression *model
 *   The model.
 * @param const struct logistic_regression_rows *rows
 *   The rows of the program, which fit into the memory.
 * @param const double *gradient
 *   The place.
 *
 * @return bool
 *   True when it shares none.
 */
static bool is_gradient_apart(const struct logistic_regression *model, const struct logistic_regression_rows *rows, const double *gradient) {
  size_t weight_count = model->settings.weight_count;
  size_t label_count = allocator_size_multiply(rows->row_count, model->settings.items_per_row);
  size_t value_count = allocator_size_multiply(label_count, weight_count);
  const struct allocator_block blocks[] = {
    allocator_read_doubles(rows->items, value_count),
    allocator_read_doubles(rows->labels, label_count),
    allocator_written_doubles(gradient, weight_count),
  };
  return allocator_are_apart(blocks, sizeof(blocks) / sizeof(blocks[0]));
}

/**
 * Calculate the loss of the model's own weights.
 *
 * @param struct logistic_regression *model
 *   The model, or NULL.
 * @param const struct logistic_regression_rows *rows
 *   The rows of the program.
 * @param double *loss_out
 *   Receives the loss. After a refusal it is as it was.
 *
 * @return enum logistic_regression_status
 *   What logistic_regression_calculate_loss() says.
 */
static enum logistic_regression_status calculate_own_loss(struct logistic_regression *model, const struct logistic_regression_rows *rows, double *loss_out) {
  if (model == NULL) {
    return LOGISTIC_REGRESSION_BAD_ARGUMENT;
  }
  enum logistic_regression_status status = check_question(model, rows);
  if (status != LOGISTIC_REGRESSION_OK) {
    return status;
  }
  double loss = logistic_regression_internal_calculate_loss(model, rows, model->weights);
  if (!num_is_finite(loss)) {
    return LOGISTIC_REGRESSION_OUT_OF_RANGE;
  }
  *loss_out = loss;
  return LOGISTIC_REGRESSION_OK;
}

/** {@inheritdoc} */
enum logistic_regression_status logistic_regression_calculate_loss(struct logistic_regression *model, const struct logistic_regression_rows *rows, double *loss_out) {
  if (loss_out == NULL) {
    return LOGISTIC_REGRESSION_BAD_ARGUMENT;
  }
  double loss = (double)NAN;
  enum logistic_regression_status status = calculate_own_loss(model, rows, &loss);

  // The place may be one of the numbers of the rows, so nothing is written before they are read.
  *loss_out = loss;
  return status;
}

/** {@inheritdoc} */
enum logistic_regression_status logistic_regression_calculate_gradient(struct logistic_regression *model, const struct logistic_regression_rows *rows, double *gradient_out) {
  if (model == NULL || gradient_out == NULL) {
    return LOGISTIC_REGRESSION_BAD_ARGUMENT;
  }
  enum logistic_regression_status status = check_question(model, rows);
  bool has_rows = (status != LOGISTIC_REGRESSION_BAD_ARGUMENT && status != LOGISTIC_REGRESSION_TOO_LARGE);
  if (has_rows && !is_gradient_apart(model, rows, gradient_out)) {
    return LOGISTIC_REGRESSION_BAD_ARGUMENT;
  }
  size_t weight_count = model->settings.weight_count;
  num_fill((double)NAN, gradient_out, weight_count);
  if (status != LOGISTIC_REGRESSION_OK) {
    return status;
  }
  status = logistic_regression_internal_calculate_derivatives(model, rows);
  if (status != LOGISTIC_REGRESSION_OK) {
    return status;
  }
  num_copy(model->gradient->items, gradient_out, weight_count);
  return LOGISTIC_REGRESSION_OK;
}
