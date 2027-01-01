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
 * @file hard_unit_tests.c
 * @brief The tests of rows that are hard to fit: one row, labels that a line separates, and very
 * large or very small numbers.
 */

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <test.h>
#include "../include/logistic_regression.h"
#include "hard_unit_tests.h"
#include "test_rows.h"

/**
 * How many rows a table has.
 */
#define ROW_COUNT 8

/**
 * Labels that a line doesn't separate.
 */
static const double mixed_labels[ROW_COUNT] = {0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0};

/**
 * Labels that a line separates in the middle.
 */
static const double split_labels[ROW_COUNT] = {0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0};

/**
 * Only yes.
 */
static const double yes_labels[ROW_COUNT] = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0};

/**
 * A fit of an intercept and one number, which goes from -3.5 to 3.5 times its size.
 */
struct hard_test {

  /**
   * What it is, for the lines of the checks.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * The size of the number.
   *
   * @var double size.
   */
  double size;

  /**
   * The labels.
   *
   * @var const double *labels.
   */
  const double *labels;

  /**
   * How many of the rows there are.
   *
   * @var size_t row_count.
   */
  size_t row_count;

  /**
   * 1 for an intercept without a penalty, and 2 for no penalty at all.
   *
   * @var size_t unpenalized_count.
   */
  size_t unpenalized_count;

  /**
   * What the fit says.
   *
   * @var enum logistic_regression_status expected.
   */
  enum logistic_regression_status expected;
};

/**
 * The fits. The penalty is 0.01.
 */
static const struct hard_test hard_tests[] = {
  {"labels that a line separates, with a penalty", 1.0, split_labels, ROW_COUNT, 1, LOGISTIC_REGRESSION_OK},
  {"only yes, with a penalty", 1.0, yes_labels, ROW_COUNT, 0, LOGISTIC_REGRESSION_OK},
  {"one row, with a penalty", 1.0, yes_labels, 1, 0, LOGISTIC_REGRESSION_OK},
  {"one row without a penalty", 1.0, yes_labels, 1, 2, LOGISTIC_REGRESSION_NO_BEST_WEIGHTS},
  {"numbers around 1e8, with a penalty", 1e8, mixed_labels, ROW_COUNT, 1, LOGISTIC_REGRESSION_OK},
  {"numbers around 1e8 without a penalty", 1e8, mixed_labels, ROW_COUNT, 2, LOGISTIC_REGRESSION_OK},
  {"numbers around 1e-8, with a penalty", 1e-8, mixed_labels, ROW_COUNT, 1, LOGISTIC_REGRESSION_OK},
  {"numbers around 1e-8 without a penalty: no step reaches the tolerance", 1e-8, mixed_labels, ROW_COUNT, 2, LOGISTIC_REGRESSION_NOT_SETTLED},
  {"numbers around 1e-200, with a penalty", 1e-200, mixed_labels, ROW_COUNT, 1, LOGISTIC_REGRESSION_OK},
  {"numbers around 1e-200 without a penalty: their squares are 0", 1e-200, mixed_labels, ROW_COUNT, 2, LOGISTIC_REGRESSION_NO_BEST_WEIGHTS},
  {"numbers around 1e200, with a penalty: their squares are infinite", 1e200, mixed_labels, ROW_COUNT, 1, LOGISTIC_REGRESSION_OUT_OF_RANGE},
  {"numbers around 1e200 without a penalty", 1e200, mixed_labels, ROW_COUNT, 2, LOGISTIC_REGRESSION_OUT_OF_RANGE},
  {"numbers around 5e307: their sum is infinite too", 5e307, split_labels, ROW_COUNT, 2, LOGISTIC_REGRESSION_OUT_OF_RANGE},
};

/**
 * Write the items of a table.
 *
 * @param double size
 *   The size of the number.
 * @param double *items_out
 *   Receives ROW_COUNT items of two numbers.
 */
static void write_items(double size, double *items_out) {
  for (size_t i = 0; i < ROW_COUNT; i++) {
    items_out[2 * i] = 1.0;
    items_out[(2 * i) + 1] = ((double)i - 3.5) * size;
  }
}

/**
 * Run one fit, and check its answer.
 *
 * @param const struct hard_test *test
 *   The fit.
 *
 * @return size_t
 *   How many checks failed.
 */
static size_t check_hard_fit(const struct hard_test *test) {
  struct logistic_regression_settings settings = make_settings(LOGISTIC_REGRESSION_YES_OR_NO, 2, 1, (test->unpenalized_count == 2) ? 0.0 : 0.01);
  settings.unpenalized_count = test->unpenalized_count;
  double items[2 * ROW_COUNT];
  write_items(test->size, items);
  const struct logistic_regression_rows rows = {.items = items, .labels = test->labels, .row_count = test->row_count};
  double weights[2] = {7.0, 7.0};
  struct logistic_regression_report report;
  enum logistic_regression_status status = fit_new_model(&settings, &rows, weights, &report);
  size_t expected_count = (test->expected == LOGISTIC_REGRESSION_OK) ? 2 : 0;
  bool has_right_weights = (count_numbers(weights, 2) == expected_count);
  return unit_test_report(test->name, "has the right answer", status == test->expected && has_right_weights && report.wrong_row == SIZE_MAX);
}

/**
 * Check that labels which a line separates have no best weights without a penalty. Which refusal it
 * is depends on the rounding of numbers near 0.
 *
 * @return size_t
 *   How many checks failed.
 */
static size_t check_separated_labels(void) {
  const struct logistic_regression_settings settings = make_settings(LOGISTIC_REGRESSION_YES_OR_NO, 2, 1, 0.0);
  double items[2 * ROW_COUNT];
  write_items(1.0, items);
  const struct logistic_regression_rows rows = {.items = items, .labels = split_labels, .row_count = ROW_COUNT};
  double weights[2] = {7.0, 7.0};
  struct logistic_regression_report report;
  enum logistic_regression_status status = fit_new_model(&settings, &rows, weights, &report);
  bool is_refused = (status == LOGISTIC_REGRESSION_NO_BEST_WEIGHTS || status == LOGISTIC_REGRESSION_NO_LOWER_LOSS || status == LOGISTIC_REGRESSION_NOT_SETTLED);
  size_t number_count = count_numbers(weights, 2);
  return unit_test_report("labels that a line separates without a penalty", "have no best weights", is_refused && report.step_count > 0 && number_count == 0);
}

/**
 * Check a fit in which no part of a step helps. The first row pulls the weight down until its
 * probability rounds to 1. Then only the second row is left, and its step is 1e80 long.
 *
 * @return size_t
 *   How many checks failed.
 */
static size_t check_hopeless_step(void) {
  const struct logistic_regression_settings settings = make_settings(LOGISTIC_REGRESSION_YES_OR_NO, 1, 1, 0.0);
  const double items[2] = {-1.0, 1e-80};
  const struct logistic_regression_rows rows = {.items = items, .labels = yes_labels, .row_count = 2};
  double weight = 7.0;
  struct logistic_regression_report report;
  enum logistic_regression_status status = fit_new_model(&settings, &rows, &weight, &report);
  bool is_refused = (status == LOGISTIC_REGRESSION_NO_LOWER_LOSS && isnan(weight));
  bool has_report = (report.step_count > 0 && report.loss > 0.3 && report.loss < 0.4);
  return unit_test_report("a step of which no part helps", "ends the fit", is_refused && has_report);
}

/**
 * Check that a fit gives up after the steps of its settings, and that a wide tolerance ends it
 * earlier.
 *
 * @return size_t
 *   How many checks failed.
 */
static size_t check_limits(void) {
  struct logistic_regression_settings settings = make_settings(LOGISTIC_REGRESSION_YES_OR_NO, 2, 1, 0.0);
  double items[2 * ROW_COUNT];
  write_items(1.0, items);
  const struct logistic_regression_rows rows = {.items = items, .labels = mixed_labels, .row_count = ROW_COUNT};
  double weights[2] = {7.0, 7.0};
  struct logistic_regression_report report;
  settings.step_limit = 2;
  enum logistic_regression_status status = fit_new_model(&settings, &rows, weights, &report);
  bool has_stopped = (status == LOGISTIC_REGRESSION_NOT_SETTLED && report.step_count == 2 && report.largest_move > settings.tolerance);
  size_t number_count = count_numbers(weights, 2);
  size_t failure_count = unit_test_report("a limit of two steps", "ends the fit", has_stopped && number_count == 0);
  settings.tolerance = report.largest_move;
  status = fit_new_model(&settings, &rows, weights, &report);
  number_count = count_numbers(weights, 2);
  has_stopped = (status == LOGISTIC_REGRESSION_OK && report.step_count == 2 && number_count == 2);
  return failure_count + unit_test_report("a tolerance as long as the second step", "is enough to settle", has_stopped);
}

/**
 * Check that no step raises the loss. Each limit of steps shows the loss after one more of them. In
 * the yes or no, one of the 300 tables has a whole step that would raise the loss to less than
 * twice as much, and others have steps that would raise it more.
 *
 * @param enum logistic_regression_kind kind
 *   What a row is.
 * @param size_t items_per_row
 *   How many items a row has.
 * @param const char *name
 *   What it is, for the line of the check.
 *
 * @return size_t
 *   How many checks failed.
 */
static size_t check_falling_loss(enum logistic_regression_kind kind, size_t items_per_row, const char *name) {
  struct logistic_regression_settings settings = make_settings(kind, 3, items_per_row, 0.001);
  size_t rising_count = 0;
  for (uint64_t seed = 0; seed < 300; seed++) {
    struct test_rows room;
    const struct logistic_regression_rows rows = write_random_rows(&settings, seed, 4, &room);
    for (size_t i = 0; i < 4 * items_per_row; i++) {
      room.items[3 * i] *= 40.0;
    }
    double last_loss = (double)INFINITY;
    for (settings.step_limit = 1; settings.step_limit <= 12; settings.step_limit++) {
      double weights[3];
      struct logistic_regression_report report;
      enum logistic_regression_status status = fit_new_model(&settings, &rows, weights, &report);
      bool is_right = (status == LOGISTIC_REGRESSION_OK || status == LOGISTIC_REGRESSION_NOT_SETTLED);
      rising_count += (is_right && report.loss <= last_loss * (1.0 + 1e-9)) ? 0 : 1;
      last_loss = report.loss;
    }
  }
  return unit_test_report(name, "has no step that raises the loss", rising_count == 0);
}

/**
 * Check a choice of one item. Its loss is 0 before the first step and after it.
 *
 * @return size_t
 *   How many checks failed.
 */
static size_t check_choice_of_one(void) {
  const struct logistic_regression_settings settings = make_settings(LOGISTIC_REGRESSION_ONE_OF_SEVERAL, 2, 1, 0.01);
  double items[2 * ROW_COUNT];
  write_items(1.0, items);
  const struct logistic_regression_rows rows = {.items = items, .labels = yes_labels, .row_count = ROW_COUNT};
  double weights[2] = {7.0, 7.0};
  struct logistic_regression_report report;
  enum logistic_regression_status status = fit_new_model(&settings, &rows, weights, &report);
  bool is_settled = (status == LOGISTIC_REGRESSION_OK && report.step_count == 1 && report.loss == 0.0);
  return unit_test_report("a choice of one item", "settles at weights of 0", is_settled && weights[0] == 0.0 && weights[1] == 0.0);
}

/** {@inheritdoc} */
size_t run_hard_unit_tests(void) {
  size_t failure_count = 0;
  for (size_t i = 0; i < sizeof(hard_tests) / sizeof(hard_tests[0]); i++) {
    failure_count += check_hard_fit(&hard_tests[i]);
  }
  failure_count += check_separated_labels();
  failure_count += check_hopeless_step();
  failure_count += check_falling_loss(LOGISTIC_REGRESSION_YES_OR_NO, 1, "a fit to steep rows with a yes or no");
  failure_count += check_falling_loss(LOGISTIC_REGRESSION_ONE_OF_SEVERAL, 4, "a fit to steep rows with a choice");
  failure_count += check_choice_of_one();
  return failure_count + check_limits();
}
