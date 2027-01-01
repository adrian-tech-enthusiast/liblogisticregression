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
 * @file undecided_unit_tests.c
 * @brief The tests of rows that don't decide the weights, which a fit has to refuse.
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <test.h>
#include "../include/logistic_regression.h"
#include "test_rows.h"
#include "undecided_unit_tests.h"

/**
 * How many weights the models of these tests have.
 */
#define WEIGHT_COUNT 4

/**
 * How many items a row with a choice has. A fifth isn't exact as a double, so what should be 0 is a
 * tiny number in many tables.
 */
#define ITEMS_PER_ROW 5

/**
 * How many items the rows of a test have together.
 */
#define ITEM_COUNT 160

/**
 * How many random tables each test has. Rounding lets only a part of them look decided.
 */
#define TABLE_COUNT 200

/**
 * Rows with a flaw in one number of each item. It is a sum of other numbers, each times a factor.
 */
struct undecided_test {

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
   * Whether one of the first three numbers is 1 and the others are 0.
   *
   * @var bool has_marks.
   */
  bool has_marks;

  /**
   * The place of the number with the flaw.
   *
   * @var size_t place.
   */
  size_t place;

  /**
   * The factor of the first number.
   *
   * @var double first.
   */
  double first;

  /**
   * The factor of the second number.
   *
   * @var double second.
   */
  double second;

  /**
   * The factor of the third number.
   *
   * @var double third.
   */
  double third;

  /**
   * The factor of the number that the first item of the row has there.
   *
   * @var double row.
   */
  double row;

  /**
   * The factor of the number that stood there.
   *
   * @var double own.
   */
  double own;

  /**
   * Whether the first step can be taken all the same.
   *
   * @var bool is_decided.
   */
  bool is_decided;
};

/**
 * The tests.
 */
static const struct undecided_test undecided_tests[] = {
  {"a yes or no with a column of zeros", LOGISTIC_REGRESSION_YES_OR_NO, false, 3, 0.0, 0.0, 0.0, 0.0, 0.0, false},
  {"a yes or no with two equal columns", LOGISTIC_REGRESSION_YES_OR_NO, false, 3, 1.0, 0.0, 0.0, 0.0, 0.0, false},
  {"a yes or no with a column that is a sum", LOGISTIC_REGRESSION_YES_OR_NO, false, 3, 1.0, 1.0, 0.0, 0.0, 0.0, false},
  {"a yes or no with three groups and an intercept", LOGISTIC_REGRESSION_YES_OR_NO, true, 3, 1.0, 1.0, 1.0, 0.0, 0.0, false},
  {"a yes or no with two columns that are almost equal", LOGISTIC_REGRESSION_YES_OR_NO, false, 3, 1.0, 0.0, 0.0, 0.0, 1e-4, true},
  {"a yes or no with a column that is its own to 2.5 millionths", LOGISTIC_REGRESSION_YES_OR_NO, false, 3, 1.0, 0.0, 0.0, 0.0, 2.5e-6, true},
  {"a yes or no with a column that is its own to half a millionth", LOGISTIC_REGRESSION_YES_OR_NO, false, 3, 1.0, 0.0, 0.0, 0.0, 5e-7, false},
  {"a choice with a column of zeros", LOGISTIC_REGRESSION_ONE_OF_SEVERAL, false, 3, 0.0, 0.0, 0.0, 0.0, 0.0, false},
  {"a choice with two equal columns", LOGISTIC_REGRESSION_ONE_OF_SEVERAL, false, 3, 1.0, 0.0, 0.0, 0.0, 0.0, false},
  {"a choice with a column that is a sum", LOGISTIC_REGRESSION_ONE_OF_SEVERAL, false, 3, 1.0, 1.0, 0.0, 0.0, 0.0, false},
  {"a choice with three groups", LOGISTIC_REGRESSION_ONE_OF_SEVERAL, true, 3, 1.0, 1.0, 1.0, 0.0, 0.0, false},
  {"a choice with a column that is the same in each row", LOGISTIC_REGRESSION_ONE_OF_SEVERAL, false, 3, 0.0, 0.0, 0.0, 1.0, 0.0, false},
  {"a choice with a first column that is the same in each row", LOGISTIC_REGRESSION_ONE_OF_SEVERAL, false, 0, 0.0, 0.0, 0.0, 1.0, 0.0, false},
  {"a choice with two columns that are almost equal", LOGISTIC_REGRESSION_ONE_OF_SEVERAL, false, 3, 1.0, 0.0, 0.0, 0.0, 1e-4, true},
  {"a choice with a column that is its own to 2.5 millionths", LOGISTIC_REGRESSION_ONE_OF_SEVERAL, false, 3, 1.0, 0.0, 0.0, 0.0, 2.5e-6, true},
  {"a choice with a column that is its own to half a millionth", LOGISTIC_REGRESSION_ONE_OF_SEVERAL, false, 3, 1.0, 0.0, 0.0, 0.0, 5e-7, false},
};

/**
 * Give an item its flaw.
 *
 * @param const struct undecided_test *test
 *   The flaw.
 * @param size_t place
 *   The place of the item among all items.
 * @param double *items
 *   The numbers of all items. Those before it have their flaw already.
 */
static void spoil_item(const struct undecided_test *test, size_t place, double *items) {
  double *item = &items[place * WEIGHT_COUNT];
  size_t first_of_row = place - (place % ITEMS_PER_ROW);
  double row_number = items[(first_of_row * WEIGHT_COUNT) + test->place];
  size_t group = (place + (place / 3)) % 3;
  for (size_t i = 0; test->has_marks && i < 3; i++) {
    item[i] = (i == group) ? 1.0 : 0.0;
  }
  double sum = (test->first * item[0]) + (test->second * item[1]) + (test->third * item[2]);
  item[test->place] = sum + (test->row * row_number) + (test->own * item[test->place]);
}

/**
 * Fit a model to many tables with the same flaw.
 *
 * @param const struct undecided_test *test
 *   The rows.
 * @param double penalty
 *   The penalty, or 0 for none.
 * @param enum logistic_regression_status expected
 *   What each fit has to say. A fit that took a step has another reason.
 *
 * @return size_t
 *   How many fits say it.
 */
static size_t count_answers(const struct undecided_test *test, double penalty, enum logistic_regression_status expected) {
  size_t items_per_row = (test->kind == LOGISTIC_REGRESSION_ONE_OF_SEVERAL) ? ITEMS_PER_ROW : 1;
  const struct logistic_regression_settings settings = make_settings(test->kind, WEIGHT_COUNT, items_per_row, penalty);
  size_t count = 0;
  for (uint64_t seed = 0; seed < TABLE_COUNT; seed++) {
    struct test_rows room;
    const struct logistic_regression_rows rows = write_random_rows(&settings, seed, ITEM_COUNT / items_per_row, &room);
    for (size_t i = 0; i < ITEM_COUNT; i++) {
      spoil_item(test, i, room.items);
    }
    double weights[WEIGHT_COUNT];
    struct logistic_regression_report report;
    enum logistic_regression_status status = fit_new_model(&settings, &rows, weights, &report);
    bool has_weights = (status == LOGISTIC_REGRESSION_OK);
    bool is_whole = (count_numbers(weights, WEIGHT_COUNT) == (has_weights ? WEIGHT_COUNT : 0));
    bool is_first_step = (has_weights || report.step_count == 0);
    if (status == expected && is_whole && is_first_step) {
      count++;
    }
  }
  return count;
}

/** {@inheritdoc} */
size_t run_undecided_unit_tests(void) {
  size_t failure_count = 0;
  for (size_t i = 0; i < sizeof(undecided_tests) / sizeof(undecided_tests[0]); i++) {
    const struct undecided_test *test = &undecided_tests[i];
    size_t refused_count = count_answers(test, 0.0, LOGISTIC_REGRESSION_NO_BEST_WEIGHTS);
    size_t fitted_count = count_answers(test, 0.01, LOGISTIC_REGRESSION_OK);
    unit_test_begin_case(test->name);
    failure_count += unit_test_size("the tables that are refused before the first step", refused_count, test->is_decided ? 0 : TABLE_COUNT);
    failure_count += unit_test_size("the tables that a penalty decides", fitted_count, TABLE_COUNT);
    unit_test_end_case();
  }
  return failure_count;
}
