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
 * @file fit.c
 * @brief Find the best weights with Newton's method, and halve each step that raises the loss.
 */

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <matrixmath.h>
#include <num.h>
#include "../include/logistic_regression.h"
#include "model.h"
#include "objective.h"
#include "rows.h"

/**
 * How much higher the loss may be after a step and still count as not raised, as a part of itself.
 * Near the best weights, the rounding moves it more than the step does.
 */
#define LOSS_TOLERANCE 1e-10

/**
 * How often a step is halved at most. What is left of it then moves nothing.
 */
#define HALVING_LIMIT 40

/**
 * The smallest part of a column's square that the columns before it may leave to it. In rows that
 * don't decide the weights it should be 0, and the rounding left up to 6e-13. A column that differs
 * from the others by less than a millionth of itself is refused with them.
 */
#define SMALLEST_OWN_PART 1e-12

/**
 * Tell whether the rows decide the weights, from the factor of the first step.
 *
 * The pivot of a column is what the columns before it leave to it. With several items in a row, the
 * Hessian is a difference, so a diagonal that should be 0 is only rounding, and so is its pivot.
 * matrix_cholesky_into() compares the two and can't see that. Here the pivot is compared with the
 * square of the column, as it was before the square of the mean was subtracted.
 *
 * The answer is the same at any weights. At the first step they are 0 and all probabilities are
 * equal, so the rounding is the smallest there.
 *
 * @param const struct logistic_regression *model
 *   The model, with the derivatives and the factor.
 *
 * @return bool
 *   False when a pivot is only rounding.
 */
static bool has_best_weights(const struct logistic_regression *model) {
  size_t size = model->hessian->row_count;
  for (size_t i = 0; i < size; i++) {
    size_t diagonal = (i * size) + i;
    double root = model->factor->items[diagonal];
    double square = model->hessian->items[diagonal] + model->mean_squares[i];
    if (root * root <= SMALLEST_OWN_PART * square) {
      return false;
    }
  }
  return true;
}

/**
 * Say what an answer of libmatrixmath means for a fit.
 *
 * @param enum matrix_status status
 *   The answer about the Hessian, or about the step.
 *
 * @return enum logistic_regression_status
 *   LOGISTIC_REGRESSION_OK, LOGISTIC_REGRESSION_NO_BEST_WEIGHTS for a Hessian that isn't
 *   positive-definite, and LOGISTIC_REGRESSION_OUT_OF_RANGE for numbers that aren't finite.
 */
static enum logistic_regression_status name_answer(enum matrix_status status) {
  if (status == MATRIX_OK) {
    return LOGISTIC_REGRESSION_OK;
  }
  return (status == MATRIX_NOT_POSITIVE_DEFINITE) ? LOGISTIC_REGRESSION_NO_BEST_WEIGHTS : LOGISTIC_REGRESSION_OUT_OF_RANGE;
}

/**
 * Calculate the step of Newton's method: the inverse of the Hessian times the gradient.
 *
 * @param struct logistic_regression *model
 *   The model, which receives the factor and the step.
 * @param const struct logistic_regression_rows *rows
 *   The rows.
 *
 * @return enum logistic_regression_status
 *   LOGISTIC_REGRESSION_OK, LOGISTIC_REGRESSION_OUT_OF_RANGE, or
 *   LOGISTIC_REGRESSION_NO_BEST_WEIGHTS.
 */
static enum logistic_regression_status calculate_step(struct logistic_regression *model, const struct logistic_regression_rows *rows) {
  enum logistic_regression_status status = logistic_regression_internal_calculate_derivatives(model, rows);
  if (status != LOGISTIC_REGRESSION_OK) {
    return status;
  }
  enum matrix_status factored = matrix_cholesky_into(model->hessian, model->factor);
  if (factored != MATRIX_OK) {
    return name_answer(factored);
  }
  enum matrix_status solved = matrix_cholesky_solve_into(model->factor, model->gradient, model->step);
  return name_answer(solved);
}

/**
 * Take the largest part of the step that doesn't raise the loss: all of it, a half, a quarter, and
 * so on.
 *
 * @param struct logistic_regression *model
 *   The model with the step, which receives the new weights.
 * @param const struct logistic_regression_rows *rows
 *   The rows.
 * @param double *loss
 *   The loss at the weights, which becomes that at the new ones.
 *
 * @return enum logistic_regression_status
 *   LOGISTIC_REGRESSION_OK, or LOGISTIC_REGRESSION_NO_LOWER_LOSS, and the weights stay as they are.
 */
static enum logistic_regression_status take_step(struct logistic_regression *model, const struct logistic_regression_rows *rows, double *loss) {
  size_t weight_count = model->settings.weight_count;
  double highest_loss = *loss + (LOSS_TOLERANCE * *loss);
  double part = 1.0;
  for (size_t halving_count = 0; halving_count <= HALVING_LIMIT; halving_count++) {
    for (size_t i = 0; i < weight_count; i++) {
      model->candidate[i] = model->weights[i] - (part * model->step->items[i]);
    }

    // A loss that is too large for a double is NaN or infinite, which isn't lower than anything.
    double candidate_loss = logistic_regression_internal_calculate_loss(model, rows, model->candidate);
    if (candidate_loss <= highest_loss) {
      num_copy(model->candidate, model->weights, weight_count);
      *loss = candidate_loss;
      return LOGISTIC_REGRESSION_OK;
    }
    part /= 2.0;
  }
  return LOGISTIC_REGRESSION_NO_LOWER_LOSS;
}

/**
 * Take steps from weights of 0 until they have settled.
 *
 * @param struct logistic_regression *model
 *   The model.
 * @param const struct logistic_regression_rows *rows
 *   Rows that were checked.
 * @param struct logistic_regression_report *report
 *   The report, which has no step yet.
 *
 * @return enum logistic_regression_status
 *   LOGISTIC_REGRESSION_OK, or why there are no best weights.
 */
static enum logistic_regression_status run_steps(struct logistic_regression *model, const struct logistic_regression_rows *rows, struct logistic_regression_report *report) {
  num_clear(model->weights, model->settings.weight_count);
  report->loss = logistic_regression_internal_calculate_loss(model, rows, model->weights);
  while (report->step_count < model->settings.step_limit) {
    enum logistic_regression_status status = calculate_step(model, rows);
    if (status != LOGISTIC_REGRESSION_OK) {
      return status;
    }
    if (report->step_count == 0 && !has_best_weights(model)) {
      return LOGISTIC_REGRESSION_NO_BEST_WEIGHTS;
    }
    status = take_step(model, rows, &report->loss);
    if (status != LOGISTIC_REGRESSION_OK) {
      return status;
    }
    report->step_count++;
    report->largest_move = num_largest_magnitude(model->step->items, model->step->count);
    if (report->largest_move <= model->settings.tolerance) {
      return LOGISTIC_REGRESSION_OK;
    }
  }
  return LOGISTIC_REGRESSION_NOT_SETTLED;
}

/**
 * Check the rows, and fit the model to them.
 *
 * @param struct logistic_regression *model
 *   The model. It has weights afterwards, or NaN in their places.
 * @param const struct logistic_regression_rows *rows
 *   The rows of the program.
 * @param struct logistic_regression_report *report
 *   The report, which has no step yet.
 *
 * @return enum logistic_regression_status
 *   What logistic_regression_fit() gives.
 */
static enum logistic_regression_status fit_model(struct logistic_regression *model, const struct logistic_regression_rows *rows, struct logistic_regression_report *report) {
  enum logistic_regression_status status = logistic_regression_internal_check_rows(model, rows, &report->wrong_row);
  if (status == LOGISTIC_REGRESSION_OK) {
    status = run_steps(model, rows, report);
  }
  model->has_weights = (status == LOGISTIC_REGRESSION_OK);
  if (!model->has_weights) {
    num_fill((double)NAN, model->weights, model->settings.weight_count);
  }
  return status;
}

/** {@inheritdoc} */
enum logistic_regression_status logistic_regression_fit(struct logistic_regression *model, const struct logistic_regression_rows *rows, struct logistic_regression_report *report_out) {
  struct logistic_regression_report report = {.step_count = 0, .loss = (double)NAN, .largest_move = (double)NAN, .wrong_row = SIZE_MAX};
  enum logistic_regression_status status = LOGISTIC_REGRESSION_BAD_ARGUMENT;
  if (model != NULL) {
    status = fit_model(model, rows, &report);
  }
  if (report_out != NULL) {
    *report_out = report;
  }
  return status;
}
