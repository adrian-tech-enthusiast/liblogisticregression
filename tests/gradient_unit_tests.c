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
 * @file gradient_unit_tests.c
 * @brief The tests that compare the gradient with finite differences of the loss.
 */

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <gradient_check.h>
#include <parameter.h>
#include <prng.h>
#include <test.h>
#include "../include/logistic_regression.h"
#include "gradient_unit_tests.h"
#include "test_rows.h"

/**
 * How many weights the models of these tests have.
 */
#define WEIGHT_COUNT 5

/**
 * How many rows they have.
 */
#define ROW_COUNT 40

/**
 * What the loss of a check needs.
 */
struct gradient_question {

  /**
   * The model.
   *
   * @var struct logistic_regression *model.
   */
  struct logistic_regression *model;

  /**
   * The rows.
   *
   * @var const struct logistic_regression_rows *rows.
   */
  const struct logistic_regression_rows *rows;

  /**
   * The weights that the check moves.
   *
   * @var const double *weights.
   */
  const double *weights;
};

/**
 * Calculate the loss at the weights as they are now.
 *
 * @param void *context
 *   The question, a struct gradient_question.
 *
 * @return double
 *   The loss, or NaN when the model refuses.
 */
static double calculate_loss(void *context) {
  const struct gradient_question *question = context;
  enum logistic_regression_status set = logistic_regression_set_weights(question->model, question->weights);
  double loss;
  enum logistic_regression_status status = logistic_regression_calculate_loss(question->model, question->rows, &loss);
  return (set == LOGISTIC_REGRESSION_OK && status == LOGISTIC_REGRESSION_OK) ? loss : (double)NAN;
}

/**
 * Check the gradient of one model at random weights.
 *
 * @param const struct logistic_regression_settings *settings
 *   The settings.
 * @param const char *name
 *   What it is, for the line of the check.
 *
 * @return size_t
 *   How many checks failed.
 */
static size_t check_gradient(const struct logistic_regression_settings *settings, const char *name) {
  struct test_rows room;
  const struct logistic_regression_rows rows = write_random_rows(settings, 31, ROW_COUNT, &room);
  struct logistic_regression *model = NULL;
  double weights[WEIGHT_COUNT];
  double gradient[WEIGHT_COUNT];
  struct prng generator = prng_start(32);
  enum prng_status filled = prng_fill_between(prng_uniform, &generator, -1.0, 1.0, weights, WEIGHT_COUNT);
  enum logistic_regression_status created = logistic_regression_create(settings, &model);
  if (filled != PRNG_OK || created != LOGISTIC_REGRESSION_OK) {
    return unit_test_report(name, "has a model", false);
  }
  enum logistic_regression_status set = logistic_regression_set_weights(model, weights);
  enum logistic_regression_status derived = logistic_regression_calculate_gradient(model, &rows, gradient);
  struct gradient_question question = {.model = model, .rows = &rows, .weights = weights};
  const struct gradient_check_loss loss = {
    .calculate = calculate_loss,
    .context = &question,
    .formula = GRADIENT_CHECK_FOUR_LOSSES,
    .step = 1e-3,
    .error_limit = 1e-10,
  };
  const struct parameter_block block = {.name = "weights", .values = weights, .gradient = gradient, .count = WEIGHT_COUNT};
  struct gradient_check_result result;
  enum gradient_check_status checked = gradient_check_block(&block, &loss, &result);
  logistic_regression_destroy(&model);
  bool has_gradient = (set == LOGISTIC_REGRESSION_OK && derived == LOGISTIC_REGRESSION_OK);
  return unit_test_report(name, "has the gradient of its loss", has_gradient && checked == GRADIENT_CHECK_OK);
}

/** {@inheritdoc} */
size_t run_gradient_unit_tests(void) {
  struct logistic_regression_settings settings = make_settings(LOGISTIC_REGRESSION_YES_OR_NO, WEIGHT_COUNT, 1, 0.0);
  size_t failure_count = check_gradient(&settings, "a yes or no without a penalty");
  settings = make_settings(LOGISTIC_REGRESSION_YES_OR_NO, WEIGHT_COUNT, 1, 0.3);
  settings.unpenalized_count = 2;
  failure_count += check_gradient(&settings, "a yes or no with two weights that have no penalty");
  settings = make_settings(LOGISTIC_REGRESSION_ONE_OF_SEVERAL, WEIGHT_COUNT, 4, 0.0);
  failure_count += check_gradient(&settings, "a choice without a penalty");
  settings = make_settings(LOGISTIC_REGRESSION_ONE_OF_SEVERAL, WEIGHT_COUNT, 4, 0.3);
  return failure_count + check_gradient(&settings, "a choice with a penalty on each weight");
}
