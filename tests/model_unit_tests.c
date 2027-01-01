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
 * @file model_unit_tests.c
 * @brief The tests of a model and its weights: what it predicts, and what stays from one fit to the
 * next.
 */

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <test.h>
#include "../include/logistic_regression.h"
#include "model_unit_tests.h"
#include "test_rows.h"

/**
 * How many items a row of the choice has.
 */
#define ITEMS_PER_ROW 6

/**
 * Create a model with one weight.
 *
 * @param enum logistic_regression_kind kind
 *   What a row is.
 * @param size_t items_per_row
 *   How many items a row has.
 * @param double weight
 *   The weight.
 *
 * @return struct logistic_regression*
 *   The model, or NULL when a call failed.
 */
static struct logistic_regression* create_with_weight(enum logistic_regression_kind kind, size_t items_per_row, double weight) {
  const struct logistic_regression_settings settings = make_settings(kind, 1, items_per_row, 0.0);
  struct logistic_regression *model = NULL;
  enum logistic_regression_status status = logistic_regression_create(&settings, &model);
  if (status != LOGISTIC_REGRESSION_OK) {
    return NULL;
  }
  status = logistic_regression_set_weights(model, &weight);
  if (status != LOGISTIC_REGRESSION_OK) {
    logistic_regression_destroy(&model);
  }
  return model;
}

/**
 * Check the probabilities of weights that were chosen by hand: 3/4 for a yes, and two times 3/8 and
 * four times 1/16 for a choice of six.
 *
 * @return size_t
 *   How many checks failed.
 */
static size_t check_known_probabilities(void) {
  const struct unit_test_tolerance tolerance = unit_test_within_part(1e-15);
  double weight = log(3.0);
  struct logistic_regression *model = create_with_weight(LOGISTIC_REGRESSION_YES_OR_NO, 1, weight);
  double one = 1.0;
  double probability[2] = {7.0, 7.0};
  enum logistic_regression_status status = logistic_regression_predict(model, &one, probability);
  size_t failure_count = unit_test_report("the probability of a yes", "is there", status == LOGISTIC_REGRESSION_OK && probability[1] == 7.0);
  failure_count += unit_test_close_value("the probability of a yes", tolerance, probability[0], 0.75);
  logistic_regression_destroy(&model);

  // The sum of the exponentials is 6 + 6 + 4 * 1 = 16.
  weight = log(6.0);
  model = create_with_weight(LOGISTIC_REGRESSION_ONE_OF_SEVERAL, ITEMS_PER_ROW, weight);
  const double items[ITEMS_PER_ROW] = {0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
  const double expected[ITEMS_PER_ROW] = {0.0625, 0.375, 0.0625, 0.0625, 0.0625, 0.375};
  double probabilities[ITEMS_PER_ROW];
  status = logistic_regression_predict(model, items, probabilities);
  logistic_regression_destroy(&model);
  failure_count += unit_test_report("the probabilities of six items", "are there", status == LOGISTIC_REGRESSION_OK);
  return failure_count + unit_test_close_array("the probabilities of six items", tolerance, probabilities, expected, ITEMS_PER_ROW);
}

/**
 * Count the calls that were refused.
 *
 * @param const enum logistic_regression_status *answers
 *   The answers to the calls.
 * @param size_t count
 *   How many there are.
 *
 * @return size_t
 *   How many of them aren't LOGISTIC_REGRESSION_OK.
 */
static size_t count_refusals(const enum logistic_regression_status *answers, size_t count) {
  size_t refused_count = 0;
  for (size_t i = 0; i < count; i++) {
    refused_count += (answers[i] == LOGISTIC_REGRESSION_OK) ? 0 : 1;
  }
  return refused_count;
}

/**
 * Check that a second fit knows nothing of the first one, and that weights can go out of a model
 * and into another one. The rows of the first fit have large numbers, so anything that stays of
 * them shows.
 *
 * @param enum logistic_regression_kind kind
 *   What a row is.
 * @param size_t items_per_row
 *   How many items a row has.
 * @param const char *name
 *   What it is, for the lines of the checks.
 *
 * @return size_t
 *   How many checks failed.
 */
static size_t check_second_fit(enum logistic_regression_kind kind, size_t items_per_row, const char *name) {
  const struct logistic_regression_settings settings = make_settings(kind, 5, items_per_row, 0.1);
  struct test_rows first_room;
  struct test_rows second_room;
  const struct logistic_regression_rows first = write_random_rows(&settings, 41, 20, &first_room);
  const struct logistic_regression_rows second = write_random_rows(&settings, 42, 30, &second_room);
  for (size_t i = 0; i < 20 * items_per_row * 5; i++) {
    first_room.items[i] *= 1e8;
  }
  struct logistic_regression *model = NULL;
  struct logistic_regression *other = NULL;
  enum logistic_regression_status created = logistic_regression_create(&settings, &model);
  enum logistic_regression_status created_too = logistic_regression_create(&settings, &other);
  if (created != LOGISTIC_REGRESSION_OK || created_too != LOGISTIC_REGRESSION_OK) {
    logistic_regression_destroy(&model);
    logistic_regression_destroy(&other);
    return unit_test_report(name, "has two models", false);
  }

  double weights[3][5];
  struct logistic_regression_report report;
  enum logistic_regression_status answers[8];
  answers[0] = logistic_regression_fit(model, &first, NULL);
  answers[1] = logistic_regression_copy_weights(model, weights[0]);
  answers[2] = logistic_regression_fit(model, &second, NULL);
  answers[3] = logistic_regression_copy_weights(model, weights[1]);
  answers[4] = logistic_regression_fit(other, &second, &report);
  answers[5] = logistic_regression_copy_weights(other, weights[2]);
  answers[6] = logistic_regression_set_weights(other, weights[0]);
  answers[7] = logistic_regression_fit(model, &first, NULL);
  size_t refused_count = count_refusals(answers, 8);
  size_t failure_count = unit_test_report(name, "does three fits", refused_count == 0);
  bool has_old_weights = unit_test_are_same_numbers(weights[0], weights[1], 5);
  failure_count += unit_test_report(name, "has other weights for other rows", !has_old_weights);
  failure_count += unit_test_identical(name, weights[1], weights[2], 5);

  double probabilities[2][ITEMS_PER_ROW];
  enum logistic_regression_status predicted = logistic_regression_predict(model, second.items, probabilities[0]);
  enum logistic_regression_status predicted_too = logistic_regression_predict(other, second.items, probabilities[1]);
  bool is_same = (predicted == LOGISTIC_REGRESSION_OK && predicted_too == LOGISTIC_REGRESSION_OK);
  is_same = is_same && unit_test_are_same_numbers(probabilities[0], probabilities[1], items_per_row);
  failure_count += unit_test_report(name, "predicts the same with weights from another model", is_same);

  double loss;
  enum logistic_regression_status set = logistic_regression_set_weights(model, weights[2]);
  enum logistic_regression_status lost = logistic_regression_calculate_loss(model, &second, &loss);
  bool is_reported = (set == LOGISTIC_REGRESSION_OK && lost == LOGISTIC_REGRESSION_OK && unit_test_is_same_number(loss, report.loss));
  failure_count += unit_test_report(name, "has the loss of its report", is_reported);
  logistic_regression_destroy(&model);
  logistic_regression_destroy(&other);
  return failure_count;
}

/**
 * Check that a model has its own copy of the settings.
 *
 * @return size_t
 *   How many checks failed.
 */
static size_t check_settings_copy(void) {
  struct logistic_regression_settings settings = make_settings(LOGISTIC_REGRESSION_YES_OR_NO, 2, 1, 0.1);
  struct test_rows room;
  const struct logistic_regression_rows rows = write_random_rows(&settings, 43, 20, &room);
  double expected[2];
  struct logistic_regression_report report;
  enum logistic_regression_status status = fit_new_model(&settings, &rows, expected, &report);
  struct logistic_regression *model = NULL;
  enum logistic_regression_status created = logistic_regression_create(&settings, &model);
  settings.penalty = 5.0;
  settings.step_limit = 1;
  double weights[2] = {7.0, 7.0};
  enum logistic_regression_status fitted = logistic_regression_fit(model, &rows, NULL);
  enum logistic_regression_status copied = logistic_regression_copy_weights(model, weights);
  logistic_regression_destroy(&model);
  bool is_right = (status == LOGISTIC_REGRESSION_OK && created == LOGISTIC_REGRESSION_OK);
  is_right = is_right && fitted == LOGISTIC_REGRESSION_OK && copied == LOGISTIC_REGRESSION_OK;
  bool is_same = unit_test_are_same_numbers(weights, expected, 2);
  return unit_test_report("settings that change after the creation", "don't change the model", is_right && is_same);
}

/**
 * Check that logistic_regression_destroy() sets the pointer to NULL, and takes one that is NULL.
 *
 * @return size_t
 *   How many checks failed.
 */
static size_t check_destroy(void) {
  struct logistic_regression *model = create_with_weight(LOGISTIC_REGRESSION_YES_OR_NO, 1, 1.0);
  bool was_there = (model != NULL);
  logistic_regression_destroy(&model);
  bool is_gone = (was_there && model == NULL);
  logistic_regression_destroy(&model);
  logistic_regression_destroy(NULL);
  return unit_test_report("logistic_regression_destroy()", "sets the pointer to NULL", is_gone);
}

/** {@inheritdoc} */
size_t run_model_unit_tests(void) {
  size_t failure_count = check_known_probabilities();
  failure_count += check_second_fit(LOGISTIC_REGRESSION_YES_OR_NO, 1, "a yes or no");
  failure_count += check_second_fit(LOGISTIC_REGRESSION_ONE_OF_SEVERAL, ITEMS_PER_ROW, "a choice of six");
  failure_count += check_settings_copy();
  return failure_count + check_destroy();
}
