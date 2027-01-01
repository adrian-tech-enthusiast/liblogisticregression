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
 * @file loop_unit_tests.c
 * @brief The tests that calculate the loss, the gradient and the first step again with plain loops,
 * and compare each bit.
 */

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <activation.h>
#include <loss.h>
#include <matrixmath.h>
#include <num.h>
#include <prng.h>
#include <test.h>
#include "../include/logistic_regression.h"
#include "loop_unit_tests.h"
#include "test_rows.h"

/**
 * The most items in a row of these tests.
 */
#define MOST_ITEMS_PER_ROW 9

/**
 * The penalty of these tests. The first weight has none.
 */
#define PENALTY 0.1

/**
 * The derivatives of the loss at some weights.
 */
struct derivatives {

  /**
   * The loss.
   *
   * @var double loss.
   */
  double loss;

  /**
   * The first derivatives.
   *
   * @var double gradient[MOST_WEIGHTS].
   */
  double gradient[MOST_WEIGHTS];

  /**
   * The second derivatives, of which only the lower triangle is there.
   *
   * @var double hessian[MOST_WEIGHTS * MOST_WEIGHTS].
   */
  double hessian[MOST_WEIGHTS * MOST_WEIGHTS];
};

/**
 * The numbers of rows with one item that the tests have: around the blocks of 32 rows and the
 * passes of 4.
 */
static const size_t row_counts[] = {1, 2, 3, 4, 5, 7, 31, 32, 33, 36, 63, 64, 65, 200};

/**
 * Write the probability of each item of a row, and add the loss of the row.
 *
 * @param const struct logistic_regression_settings *settings
 *   The settings.
 * @param const double *items
 *   The items of the row.
 * @param const double *labels
 *   Their labels.
 * @param const double *weights
 *   The weights.
 * @param double *probabilities_out
 *   Receives the probabilities.
 * @param double *loss
 *   The sum of the losses.
 */
static void add_row_loss(const struct logistic_regression_settings *settings, const double *items, const double *labels, const double *weights, double *probabilities_out, double *loss) {
  double scores[MOST_ITEMS_PER_ROW];
  num_clear(scores, MOST_ITEMS_PER_ROW);
  size_t chosen = 0;
  for (size_t i = 0; i < settings->items_per_row; i++) {
    for (size_t k = 0; k < settings->weight_count; k++) {
      scores[i] += weights[k] * items[(i * settings->weight_count) + k];
    }
    chosen = (labels[i] == 1.0) ? i : chosen;
  }
  if (settings->kind == LOGISTIC_REGRESSION_YES_OR_NO) {
    probabilities_out[0] = activation_sigmoid(scores[0]);
    *loss += loss_binary_cross_entropy(scores[0], labels[0]);
    return;
  }
  double row_loss;
  enum loss_status lost = loss_softmax_cross_entropy(chosen, scores, settings->items_per_row, &row_loss);
  enum activation_status activated = activation_softmax(scores, probabilities_out, settings->items_per_row);
  *loss += (lost == LOSS_OK && activated == ACTIVATION_OK) ? row_loss : (double)NAN;
}

/**
 * Add one row to the derivatives, one item after the other.
 *
 * @param const struct logistic_regression_settings *settings
 *   The settings.
 * @param const double *items
 *   The items of the row.
 * @param const double *labels
 *   Their labels.
 * @param const double *probabilities
 *   Their probabilities.
 * @param struct derivatives *sums
 *   The derivatives.
 */
static void add_row(const struct logistic_regression_settings *settings, const double *items, const double *labels, const double *probabilities, struct derivatives *sums) {
  size_t count = settings->weight_count;
  bool is_choice = (settings->kind == LOGISTIC_REGRESSION_ONE_OF_SEVERAL);
  double mean[MOST_WEIGHTS] = {0.0};
  for (size_t i = 0; i < settings->items_per_row; i++) {
    const double *item = &items[i * count];
    double curvature = is_choice ? probabilities[i] : probabilities[i] * (1.0 - probabilities[i]);
    for (size_t k = 0; k < count; k++) {
      sums->gradient[k] += (probabilities[i] - labels[i]) * item[k];
      mean[k] += probabilities[i] * item[k];
      for (size_t j = 0; j <= k; j++) {
        sums->hessian[(k * count) + j] += (curvature * item[j]) * item[k];
      }
    }
  }
  for (size_t k = 0; is_choice && k < count; k++) {
    for (size_t j = 0; j <= k; j++) {
      sums->hessian[(k * count) + j] -= mean[j] * mean[k];
    }
  }
}

/**
 * Calculate the loss and its derivatives with plain loops.
 *
 * @param const struct logistic_regression_settings *settings
 *   The settings. The first weight has no penalty.
 * @param const struct logistic_regression_rows *rows
 *   The rows.
 * @param const double *weights
 *   The weights.
 * @param struct derivatives *result
 *   Receives them.
 */
static void calculate_plainly(const struct logistic_regression_settings *settings, const struct logistic_regression_rows *rows, const double *weights, struct derivatives *result) {
  *result = (struct derivatives){.loss = 0.0};
  size_t count = settings->weight_count;
  for (size_t row = 0; row < rows->row_count; row++) {
    const double *items = &rows->items[row * settings->items_per_row * count];
    const double *labels = &rows->labels[row * settings->items_per_row];
    double probabilities[MOST_ITEMS_PER_ROW];
    add_row_loss(settings, items, labels, weights, probabilities, &result->loss);
    add_row(settings, items, labels, probabilities, result);
  }
  double part = 1.0 / (double)rows->row_count;
  double squares = 0.0;
  for (size_t k = 0; k < count; k++) {
    for (size_t j = 0; j <= k; j++) {
      result->hessian[(k * count) + j] *= part;
    }
    result->gradient[k] *= part;
    if (k > 0) {
      squares += weights[k] * weights[k];
      result->gradient[k] += PENALTY * weights[k];
      result->hessian[(k * count) + k] += PENALTY;
    }
  }
  result->loss = (result->loss / (double)rows->row_count) + ((PENALTY / 2.0) * squares);
}

/**
 * Calculate how far the first step of Newton's method moves the weight that it moves most.
 *
 * @param const struct derivatives *derivatives
 *   The derivatives at weights of 0.
 * @param size_t count
 *   How many weights there are.
 *
 * @return double
 *   The distance, or NaN when there is no step.
 */
static double calculate_first_move(const struct derivatives *derivatives, size_t count) {
  struct matrix *hessian = matrix_create_from_array(derivatives->hessian, count, count);
  struct matrix *factor = matrix_create(count, count);
  struct vector *gradient = vector_create(count);
  struct vector *step = vector_create(count);
  double move = (double)NAN;
  bool has_matrices = (hessian != NULL && factor != NULL);
  if (has_matrices && gradient != NULL && step != NULL) {
    num_copy(derivatives->gradient, gradient->items, count);
    enum matrix_status factored = matrix_cholesky_into(hessian, factor);
    enum matrix_status solved = matrix_cholesky_solve_into(factor, gradient, step);
    move = (factored == MATRIX_OK && solved == MATRIX_OK) ? num_largest_magnitude(step->items, count) : (double)NAN;
  }
  matrix_destroy(&hessian);
  matrix_destroy(&factor);
  vector_destroy(&gradient);
  vector_destroy(&step);
  return move;
}

/**
 * Compare one model with the plain loops: its loss and its gradient at random weights, and its
 * first step.
 *
 * @param const struct logistic_regression_settings *settings
 *   The settings. They allow one step.
 * @param size_t row_count
 *   How many rows there are.
 *
 * @return bool
 *   True when every bit is the same.
 */
static bool is_same_as_plain(const struct logistic_regression_settings *settings, size_t row_count) {
  struct test_rows room;
  size_t count = settings->weight_count;
  const struct logistic_regression_rows rows = write_random_rows(settings, (100 * row_count) + count, row_count, &room);
  struct logistic_regression *model = NULL;
  enum logistic_regression_status created = logistic_regression_create(settings, &model);
  if (created != LOGISTIC_REGRESSION_OK) {
    return false;
  }

  const double zeros[MOST_WEIGHTS] = {0.0};
  struct derivatives plain;
  struct logistic_regression_report report;
  calculate_plainly(settings, &rows, zeros, &plain);
  double move = calculate_first_move(&plain, count);
  enum logistic_regression_status fitted = logistic_regression_fit(model, &rows, &report);
  bool is_same = (fitted == LOGISTIC_REGRESSION_NOT_SETTLED && report.step_count == 1);
  is_same = is_same && unit_test_is_same_number(report.largest_move, move);

  double weights[MOST_WEIGHTS];
  struct prng generator = prng_start(row_count);
  enum prng_status filled = prng_fill_between(prng_uniform, &generator, -1.0, 1.0, weights, count);
  calculate_plainly(settings, &rows, weights, &plain);
  double loss;
  double gradient[MOST_WEIGHTS];
  enum logistic_regression_status set = logistic_regression_set_weights(model, weights);
  enum logistic_regression_status lost = logistic_regression_calculate_loss(model, &rows, &loss);
  enum logistic_regression_status derived = logistic_regression_calculate_gradient(model, &rows, gradient);
  logistic_regression_destroy(&model);
  is_same = is_same && filled == PRNG_OK && set == LOGISTIC_REGRESSION_OK;
  is_same = is_same && lost == LOGISTIC_REGRESSION_OK && derived == LOGISTIC_REGRESSION_OK;
  return is_same && unit_test_is_same_number(loss, plain.loss) && unit_test_are_same_numbers(gradient, plain.gradient, count);
}

/**
 * Make the settings of these tests.
 *
 * @param enum logistic_regression_kind kind
 *   What a row is.
 * @param size_t weight_count
 *   How many weights the model has.
 * @param size_t items_per_row
 *   How many items a row has.
 *
 * @return struct logistic_regression_settings
 *   The settings, with one step and a first weight without a penalty.
 */
static struct logistic_regression_settings make_one_step(enum logistic_regression_kind kind, size_t weight_count, size_t items_per_row) {
  struct logistic_regression_settings settings = make_settings(kind, weight_count, items_per_row, PENALTY);
  settings.unpenalized_count = 1;
  settings.step_limit = 1;
  return settings;
}

/** {@inheritdoc} */
size_t run_loop_unit_tests(void) {
  size_t different_count = 0;
  for (size_t weight_count = 2; weight_count <= MOST_WEIGHTS; weight_count++) {
    for (size_t i = 0; i < sizeof(row_counts) / sizeof(row_counts[0]); i++) {
      const struct logistic_regression_settings settings = make_one_step(LOGISTIC_REGRESSION_YES_OR_NO, weight_count, 1);
      different_count += is_same_as_plain(&settings, row_counts[i]) ? 0 : 1;
    }
  }
  size_t failure_count = unit_test_report("1 to 200 rows of one item", "have the bits of plain loops", different_count == 0);

  different_count = 0;
  for (size_t weight_count = 2; weight_count <= MOST_WEIGHTS; weight_count++) {
    for (size_t items_per_row = 2; items_per_row <= MOST_ITEMS_PER_ROW; items_per_row++) {
      const struct logistic_regression_settings settings = make_one_step(LOGISTIC_REGRESSION_ONE_OF_SEVERAL, weight_count, items_per_row);
      different_count += is_same_as_plain(&settings, 1 + ((weight_count * items_per_row) % 20)) ? 0 : 1;
    }
  }
  return failure_count + unit_test_report("rows of 2 to 9 items", "have the bits of plain loops", different_count == 0);
}
