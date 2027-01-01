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
 * @file thread_unit_tests.c
 * @brief The test of several threads that predict with one model.
 */

#include <stdbool.h>
#include <stddef.h>
#include <test.h>
#include <test_threads.h>
#include "../include/logistic_regression.h"
#include "test_rows.h"
#include "thread_unit_tests.h"

/**
 * How many threads there are.
 */
#define THREAD_COUNT 4

/**
 * How many rows each of them predicts.
 */
#define ROW_COUNT 40

/**
 * How many items a row has.
 */
#define ITEMS_PER_ROW 5

/**
 * What a thread gets.
 */
struct thread_work {

  /**
   * The model of all threads.
   *
   * @var const struct logistic_regression *model.
   */
  const struct logistic_regression *model;

  /**
   * The items of all rows.
   *
   * @var const double *items.
   */
  const double *items;

  /**
   * The probabilities that one thread has calculated.
   *
   * @var const double *expected.
   */
  const double *expected;
};

/**
 * Predict every row, and compare the probabilities with those of one thread.
 *
 * @param void *context
 *   The work, a struct thread_work.
 *
 * @return size_t
 *   How many rows are wrong.
 */
static size_t predict_rows(void *context) {
  const struct thread_work *work = context;
  size_t wrong_count = 0;
  for (size_t row = 0; row < ROW_COUNT; row++) {
    double probabilities[ITEMS_PER_ROW];
    enum logistic_regression_status status = logistic_regression_predict(work->model, &work->items[row * ITEMS_PER_ROW * 3], probabilities);
    bool is_same = unit_test_are_same_numbers(probabilities, &work->expected[row * ITEMS_PER_ROW], ITEMS_PER_ROW);
    wrong_count += (status == LOGISTIC_REGRESSION_OK && is_same) ? 0 : 1;
  }
  return wrong_count;
}

/** {@inheritdoc} */
size_t run_thread_unit_tests(void) {
  const struct logistic_regression_settings settings = make_settings(LOGISTIC_REGRESSION_ONE_OF_SEVERAL, 3, ITEMS_PER_ROW, 0.1);
  struct test_rows room;
  const struct logistic_regression_rows rows = write_random_rows(&settings, 71, ROW_COUNT, &room);
  struct logistic_regression *model = NULL;
  enum logistic_regression_status created = logistic_regression_create(&settings, &model);
  enum logistic_regression_status fitted = logistic_regression_fit(model, &rows, NULL);
  double expected[ROW_COUNT * ITEMS_PER_ROW];
  size_t refused_count = 0;
  for (size_t row = 0; row < ROW_COUNT; row++) {
    enum logistic_regression_status status = logistic_regression_predict(model, &rows.items[row * ITEMS_PER_ROW * 3], &expected[row * ITEMS_PER_ROW]);
    refused_count += (status == LOGISTIC_REGRESSION_OK) ? 0 : 1;
  }
  struct thread_work work = {.model = model, .items = rows.items, .expected = expected};
  void *const contexts[THREAD_COUNT] = {&work, &work, &work, &work};
  size_t wrong_count = unit_test_run_threads(predict_rows, contexts, THREAD_COUNT);
  logistic_regression_destroy(&model);
  bool has_model = (created == LOGISTIC_REGRESSION_OK && fitted == LOGISTIC_REGRESSION_OK && refused_count == 0);
  return unit_test_report("four threads with one model", "predict what one thread does", has_model && wrong_count == 0);
}
