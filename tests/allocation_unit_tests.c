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
 * @file allocation_unit_tests.c
 * @brief The tests of missing memory, and of the promise that only the creation of a model needs
 * some.
 */

#include <stddef.h>
#include <allocator_counter.h>
#include <test.h>
#include "../include/logistic_regression.h"
#include "allocation_unit_tests.h"
#include "test_rows.h"

/**
 * How often the creation of a model asks for memory: for the model, for its 7 arrays, and twice for
 * each of its 2 vectors and 2 matrices.
 */
#define MODEL_REQUESTS (1 + 7 + 4 + 4)

/**
 * Create a model, and use each of its functions. Only the creation may ask for memory.
 *
 * @param void *context
 *   The settings, a struct logistic_regression_settings.
 *
 * @return enum allocator_job_result
 *   How the job ended.
 */
static enum allocator_job_result run_model(void *context) {
  const struct logistic_regression_settings *settings = context;
  struct test_rows room;
  const struct logistic_regression_rows rows = write_random_rows(settings, 61, 20, &room);
  struct logistic_regression *model = NULL;
  enum logistic_regression_status created = logistic_regression_create(settings, &model);
  if (created == LOGISTIC_REGRESSION_NO_MEMORY && model == NULL) {
    return ALLOCATOR_JOB_FAILED;
  }
  double numbers[MOST_WEIGHTS];
  double loss;
  enum logistic_regression_status answers[7] = {created}; // C gives the calls of a list no order, so each has its line.
  answers[1] = logistic_regression_fit(model, &rows, NULL);
  answers[2] = logistic_regression_predict(model, rows.items, numbers);
  answers[3] = logistic_regression_calculate_loss(model, &rows, &loss);
  answers[4] = logistic_regression_calculate_gradient(model, &rows, numbers);
  answers[5] = logistic_regression_copy_weights(model, numbers);
  answers[6] = logistic_regression_set_weights(model, numbers);
  size_t refused_count = 0;
  for (size_t i = 0; i < sizeof(answers) / sizeof(answers[0]); i++) {
    refused_count += (answers[i] == LOGISTIC_REGRESSION_OK) ? 0 : 1;
  }
  logistic_regression_destroy(&model);
  return (refused_count == 0) ? ALLOCATOR_JOB_DONE : ALLOCATOR_JOB_WRONG;
}

/**
 * Let each request for memory of a model fail.
 *
 * @param struct logistic_regression_settings *settings
 *   The settings of the model.
 * @param const char *name
 *   What it is, for the line of the check.
 *
 * @return size_t
 *   How many checks failed.
 */
static size_t check_requests(struct logistic_regression_settings *settings, const char *name) {
  struct allocator_counter *counter = allocator_counter_of_program();
  const struct allocator_counter_job job = {.run = run_model, .context = settings, .request_count = MODEL_REQUESTS};
  struct allocator_counter_result result = allocator_counter_fail_both_ways(counter, &job);
  return unit_test_report(name, result.text, result.is_right);
}

/** {@inheritdoc} */
size_t run_allocation_unit_tests(void) {
  struct logistic_regression_settings yes_or_no = make_settings(LOGISTIC_REGRESSION_YES_OR_NO, 4, 1, 0.1);
  struct logistic_regression_settings choice = make_settings(LOGISTIC_REGRESSION_ONE_OF_SEVERAL, 4, 5, 0.1);
  size_t failure_count = check_requests(&yes_or_no, "a model for a yes or no");
  return failure_count + check_requests(&choice, "a model for a choice");
}
