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
 * @file answer_unit_tests.c
 * @brief The tests of fits whose answer is known: by hand, or from a program with 60 digits.
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <test.h>
#include "../include/logistic_regression.h"
#include "answer_unit_tests.h"
#include "test_rows.h"

/**
 * The natural logarithm of 3.
 */
#define LOG_3 1.0986122886681098

/**
 * The largest distance of a weight from its answer.
 */
#define WEIGHT_DISTANCE 1e-12

/**
 * A fit and its answer.
 */
struct answer_test {

  /**
   * What it is, for the lines of the checks.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * What a row is.
   *
   * @var enum logistic_regression_kind kind.
   */
  enum logistic_regression_kind kind;

  /**
   * How many weights the model has.
   *
   * @var size_t weight_count.
   */
  size_t weight_count;

  /**
   * How many items a row has.
   *
   * @var size_t items_per_row.
   */
  size_t items_per_row;

  /**
   * How many of the first weights have no penalty.
   *
   * @var size_t unpenalized_count.
   */
  size_t unpenalized_count;

  /**
   * The penalty.
   *
   * @var double penalty.
   */
  double penalty;

  /**
   * How many rows there are.
   *
   * @var size_t row_count.
   */
  size_t row_count;

  /**
   * The items.
   *
   * @var const double *items.
   */
  const double *items;

  /**
   * The labels.
   *
   * @var const double *labels.
   */
  const double *labels;

  /**
   * The right weights.
   *
   * @var double weights[3].
   */
  double weights[3];

  /**
   * The right loss.
   *
   * @var double loss.
   */
  double loss;
};

/**
 * Items that are only the 1 of an intercept.
 */
static const double ones[] = {1.0, 1.0, 1.0, 1.0};

/**
 * Three yes and a no.
 */
static const double three_of_four[] = {1.0, 1.0, 1.0, 0.0};

/**
 * An intercept and a column of zeros.
 */
static const double zero_column[] = {1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0};

/**
 * An intercept, and the group that a row belongs to.
 */
static const double groups[] = {1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0};

/**
 * One yes in the first group, and three in the second one.
 */
static const double group_labels[] = {1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0};

/**
 * Four rows of two items. Only the first one of each row has the mark.
 */
static const double marks_of_two[] = {1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0};

/**
 * Three of the four rows chose the item with the mark.
 */
static const double choices_of_two[] = {1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0};

/**
 * Four rows of three items. The mark is on another item each time.
 */
static const double marks_of_three[] = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0};

/**
 * Three of the four rows chose the item with the mark.
 */
static const double choices_of_three[] = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0};

/**
 * Ten items with an intercept and two numbers.
 */
static const double plain_items[] = {
  1.0, 0.3, -1.2,
  1.0, -0.7, 0.4,
  1.0, 1.9, 0.1,
  1.0, -1.1, -0.6,
  1.0, 0.8, 1.7,
  1.0, -0.2, -0.9,
  1.0, 2.3, 0.6,
  1.0, -1.6, 1.3,
  1.0, 0.5, -0.4,
  1.0, -0.9, 0.2,
};

/**
 * Their labels.
 */
static const double plain_labels[] = {1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0};

/**
 * Six rows of three items with two numbers.
 */
static const double choice_items[] = {
  0.4, -1.1, -0.3, 0.7, 1.2, 0.1,
  -0.8, 0.9, 0.6, -0.5, 0.1, 1.4,
  1.7, -0.2, -1.3, 0.3, 0.2, -0.6,
  -0.4, 1.1, 0.9, 0.8, -1.5, -0.7,
  0.7, 0.2, -0.1, -1.6, 1.1, 0.5,
  -0.6, -0.3, 0.3, 1.9, 0.8, -0.9,
};

/**
 * Their labels.
 */
static const double choice_labels[] = {
  0.0, 0.0, 1.0,
  0.0, 1.0, 0.0,
  1.0, 0.0, 0.0,
  1.0, 0.0, 0.0,
  0.0, 0.0, 1.0,
  0.0, 1.0, 0.0,
};

/**
 * Two rows of three items. A whole step of Newton's method raises their loss on the way.
 */
static const double steep_items[] = {
  40.0, -4.0, -20.0, 0.0, 0.0, 5.0,
  3.0, -80.0, 1.0, -80.0, 120.0, 1.0,
};

/**
 * Their labels.
 */
static const double steep_labels[] = {0.0, 1.0, 0.0, 1.0, 0.0, 0.0};

/**
 * The fits. The first six are by hand:
 *
 * - With an intercept alone, its sigmoid is the part of yes, so it is log(3/1) for three of four.
 * - For one row with a yes and the number 1, the penalty times w is 1 - sigmoid(w). It is 1/4 at w
 *   = log(3), so this is the weight for a penalty of 1 / (4 log(3)).
 * - With one mark among two items, its probability is the sigmoid of the weight.
 * - With one mark among three items, it is exp(w) / (exp(w) + 2), which is 3/4 at w = log(6).
 *
 * The others were calculated by a program of their own, with 60 digits (Python 3.14.4, decimal).
 */
static const struct answer_test answer_tests[] = {
  {"an intercept alone", LOGISTIC_REGRESSION_YES_OR_NO, 1, 1, 1, 0.0, 4, ones, three_of_four, {LOG_3}, 0.5623351446188084},
  {"an intercept and a column of zeros", LOGISTIC_REGRESSION_YES_OR_NO, 2, 1, 1, 0.01, 4, zero_column, three_of_four, {LOG_3, 0.0}, 0.5623351446188084},
  {"two groups", LOGISTIC_REGRESSION_YES_OR_NO, 2, 1, 2, 0.0, 8, groups, group_labels, {-LOG_3, 2.0 * LOG_3}, 0.5623351446188084},
  {"one row with a penalty", LOGISTIC_REGRESSION_YES_OR_NO, 1, 1, 0, 0.22755980665670936, 1, ones, three_of_four, {LOG_3}, 0.42500860853529465},
  {"a mark on one of two", LOGISTIC_REGRESSION_ONE_OF_SEVERAL, 1, 2, 1, 0.0, 4, marks_of_two, choices_of_two, {LOG_3}, 0.5623351446188084},
  {"a mark on one of three", LOGISTIC_REGRESSION_ONE_OF_SEVERAL, 1, 3, 1, 0.0, 4, marks_of_three, choices_of_three, {1.791759469228055}, 0.73562193975879464},
  {"yes or no with a penalty", LOGISTIC_REGRESSION_YES_OR_NO, 3, 1, 1, 0.1, 10, plain_items, plain_labels, {-0.034650834314151627, 0.63076530026328137, -0.50221396186981859}, 0.58181305385417348},
  {"yes or no without a penalty", LOGISTIC_REGRESSION_YES_OR_NO, 3, 1, 3, 0.0, 10, plain_items, plain_labels, {-0.064020265827141959, 0.95292138918062042, -0.9152561527310672}, 0.53004343130470322},
  {"one of three with a penalty", LOGISTIC_REGRESSION_ONE_OF_SEVERAL, 2, 3, 0, 0.05, 6, choice_items, choice_labels, {1.1115911268574248, 0.57149899666312631}, 0.72605252293960165},
  {"one of three without a penalty", LOGISTIC_REGRESSION_ONE_OF_SEVERAL, 2, 3, 2, 0.0, 6, choice_items, choice_labels, {1.3569181352950086, 0.66184846825743304}, 0.6792686715198456},
  {"a step that is halved", LOGISTIC_REGRESSION_ONE_OF_SEVERAL, 2, 3, 2, 0.0, 2, steep_items, steep_labels, {-0.1019999190345576, -0.47812670141072378}, 0.41338908865696405},
};

/**
 * Fit a model, and compare the weights, the loss and the report with the answer.
 *
 * @param const struct answer_test *test
 *   The fit.
 *
 * @return size_t
 *   How many checks failed.
 */
static size_t check_answer(const struct answer_test *test) {
  struct logistic_regression_settings settings = make_settings(test->kind, test->weight_count, test->items_per_row, test->penalty);
  settings.unpenalized_count = test->unpenalized_count;
  const struct logistic_regression_rows rows = {.items = test->items, .labels = test->labels, .row_count = test->row_count};
  double weights[3] = {7.0, 7.0, 7.0};
  struct logistic_regression_report report = {.step_count = 0, .loss = 7.0, .largest_move = 7.0, .wrong_row = 0};
  enum logistic_regression_status status = fit_new_model(&settings, &rows, weights, &report);
  const struct unit_test_tolerance distance = unit_test_within(WEIGHT_DISTANCE);
  const struct unit_test_tolerance part = unit_test_within_part(1e-14);

  unit_test_begin_case(test->name);
  size_t failure_count = unit_test_report("logistic_regression_fit()", "has an answer", status == LOGISTIC_REGRESSION_OK);
  failure_count += unit_test_close_array("the weights", distance, weights, test->weights, test->weight_count);
  failure_count += unit_test_close_value("the loss", part, report.loss, test->loss);
  bool has_settled = (report.step_count > 0 && report.largest_move >= 0.0 && report.largest_move <= settings.tolerance);
  failure_count += unit_test_report("the report", "says that the weights have settled", has_settled && report.wrong_row == SIZE_MAX);
  unit_test_end_case();
  return failure_count;
}

/** {@inheritdoc} */
size_t run_answer_unit_tests(void) {
  size_t failure_count = 0;
  for (size_t i = 0; i < sizeof(answer_tests) / sizeof(answer_tests[0]); i++) {
    failure_count += check_answer(&answer_tests[i]);
  }
  return failure_count;
}
